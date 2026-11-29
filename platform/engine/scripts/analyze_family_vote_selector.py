from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from azcall.evaluation import edit_counts, gold_tokens, prediction_tokens
from azcall.rover import RoverToken, _align_to_anchor


def _family_directory(value: str) -> tuple[str, str, Path]:
    label, separator, raw_path = value.partition("=")
    name, family_separator, family = label.partition(":")
    if (
        not separator
        or not family_separator
        or not name.strip()
        or not family.strip()
        or not raw_path.strip()
    ):
        raise argparse.ArgumentTypeError("Expected NAME:FAMILY=DIRECTORY")
    return name.strip(), family.strip(), Path(raw_path.strip()).resolve()


def _tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def _errors(reference: list[str], hypothesis: list[str]) -> Counter:
    edits = edit_counts(reference, hypothesis)
    return Counter(
        substitutions=edits.substitutions,
        deletions=edits.deletions,
        insertions=edits.insertions,
        errors=edits.substitutions + edits.deletions + edits.insertions,
    )


def _candidate_key(token: RoverToken | None) -> str | None:
    return None if token is None else token.normalized


def _select_key(
    current_key: str,
    votes: dict[str | None, list[tuple[str, str]]],
    *,
    minimum_provider_support: int,
    minimum_family_support: int,
    minimum_provider_margin: int,
    minimum_family_margin: int,
) -> str | None:
    ranked = sorted(
        votes.items(),
        key=lambda item: (
            len({family for _name, family in item[1]}),
            len(item[1]),
            item[0] is not None,
            item[0] or "",
        ),
        reverse=True,
    )
    if not ranked:
        return current_key
    alternative, supporters = ranked[0]
    current_supporters = votes.get(current_key, [])
    alternative_families = {family for _name, family in supporters}
    current_families = {family for _name, family in current_supporters}
    provider_margin = len(supporters) - len(current_supporters)
    family_margin = len(alternative_families) - len(current_families)
    numeric_change = current_key.startswith("num:") or (
        alternative is not None and alternative.startswith("num:")
    )
    can_change = (
        alternative != current_key
        and len(supporters) >= minimum_provider_support
        and len(alternative_families) >= minimum_family_support
        and provider_margin >= minimum_provider_margin
        and family_margin >= minimum_family_margin
    )
    if numeric_change:
        can_change = (
            can_change
            and alternative is not None
            and len(alternative_families) >= 3
        )
    return alternative if can_change else current_key


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure a family-balanced, numeric-protected anchor selector"
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_family_directory, required=True
    )
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    rows = []
    for raw in tasks:
        call_id = str(raw["call_id"])
        source_id = str(
            raw.get("clip_provenance", {}).get("original_source_id")
            or raw.get("source_id")
        )
        gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        reference = gold_tokens(gold)
        anchor_result = json.loads(
            (anchor_root / f"{call_id}.json").read_text(encoding="utf-8")
        )
        anchor = _tokens(prediction_tokens(anchor_result))
        alignments = []
        for name, family, directory in args.candidate_set:
            candidate_result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            aligned, _gaps = _align_to_anchor(
                anchor, _tokens(prediction_tokens(candidate_result))
            )
            alignments.append((name, family, aligned))
        rows.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "reference": reference,
                "anchor": anchor,
                "alignments": alignments,
            }
        )

    baseline = Counter()
    baseline_groups: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        counts = _errors(
            row["reference"], [token.normalized for token in row["anchor"]]
        )
        baseline.update(counts)
        baseline["reference_words"] += len(row["reference"])
        baseline_groups[row["source_id"]].update(counts)

    configurations = []
    for minimum_provider_support in range(2, len(args.candidate_set) + 1):
        for minimum_family_support in range(2, 5):
            for minimum_provider_margin in (1, 2):
                for minimum_family_margin in (1, 2):
                    totals = Counter()
                    groups: dict[str, Counter] = defaultdict(Counter)
                    changed = Counter()
                    calls = []
                    for row in rows:
                        hypothesis: list[str] = []
                        call_changes = Counter()
                        for position, current in enumerate(row["anchor"]):
                            current_key = current.normalized
                            votes: dict[str | None, list[tuple[str, str]]] = defaultdict(
                                list
                            )
                            for name, family, aligned in row["alignments"]:
                                votes[_candidate_key(aligned[position])].append(
                                    (name, family)
                                )
                            selected = _select_key(
                                current_key,
                                votes,
                                minimum_provider_support=minimum_provider_support,
                                minimum_family_support=minimum_family_support,
                                minimum_provider_margin=minimum_provider_margin,
                                minimum_family_margin=minimum_family_margin,
                            )
                            if selected != current_key:
                                call_changes[
                                    "deletions" if selected is None else "substitutions"
                                ] += 1
                            if selected is not None:
                                hypothesis.append(selected)
                        counts = _errors(row["reference"], hypothesis)
                        totals.update(counts)
                        groups[row["source_id"]].update(counts)
                        changed.update(call_changes)
                        calls.append(
                            {
                                "call_id": row["call_id"],
                                "errors": counts["errors"],
                                "baseline_errors": _errors(
                                    row["reference"],
                                    [
                                        token.normalized
                                        for token in row["anchor"]
                                    ],
                                )["errors"],
                                "changes": dict(call_changes),
                            }
                        )
                    group_deltas = {
                        source_id: group_counts["errors"]
                        - baseline_groups[source_id]["errors"]
                        for source_id, group_counts in groups.items()
                    }
                    configurations.append(
                        {
                            "minimum_provider_support": minimum_provider_support,
                            "minimum_family_support": minimum_family_support,
                            "minimum_provider_margin": minimum_provider_margin,
                            "minimum_family_margin": minimum_family_margin,
                            "errors": totals["errors"],
                            "micro_word_accuracy": round(
                                1
                                - totals["errors"]
                                / max(1, baseline["reference_words"]),
                                6,
                            ),
                            "error_delta": totals["errors"] - baseline["errors"],
                            "changes": dict(changed),
                            "regressed_source_groups": sum(
                                delta > 0 for delta in group_deltas.values()
                            ),
                            "improved_source_groups": sum(
                                delta < 0 for delta in group_deltas.values()
                            ),
                            "group_error_deltas": group_deltas,
                            "calls": calls,
                        }
                    )

    safe = [
        row
        for row in configurations
        if row["error_delta"] < 0 and row["regressed_source_groups"] == 0
    ]
    configurations.sort(
        key=lambda row: (
            row["errors"],
            row["regressed_source_groups"],
            -row["minimum_family_support"],
            -row["minimum_provider_support"],
        )
    )
    print(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_count": len(args.candidate_set),
                "candidate_family_count": len(
                    {family for _name, family, _directory in args.candidate_set}
                ),
                "baseline": dict(baseline),
                "safe_improving_configuration_count": len(safe),
                "safe_improving_configurations": safe,
                "configurations": configurations,
                "note": (
                    "Diagnostic only. Numeric deletion is forbidden and Gemini "
                    "variants count as one correlated acoustic family."
                ),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
