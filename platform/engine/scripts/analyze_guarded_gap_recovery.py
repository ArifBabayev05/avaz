from __future__ import annotations

import argparse
import json
import re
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


def _best_gap(
    candidates: list[tuple[str, str, dict[int, list[RoverToken]]]],
    position: int,
    *,
    minimum_provider_support: int,
    minimum_family_support: int,
    minimum_numeric_family_support: int,
) -> list[RoverToken]:
    votes: dict[tuple[str, ...], list[tuple[str, str, list[RoverToken]]]] = defaultdict(
        list
    )
    for name, family, gaps in candidates:
        tokens = gaps.get(position, [])
        key = tuple(token.normalized for token in tokens)
        if key:
            votes[key].append((name, family, tokens))
    ranked = sorted(
        votes.items(),
        key=lambda item: (
            len({family for _name, family, _tokens in item[1]}),
            len(item[1]),
            len(item[0]),
            item[0],
        ),
        reverse=True,
    )
    if not ranked:
        return []
    key, supporters = ranked[0]
    if len(ranked) > 1:
        first_rank = (
            len({family for _name, family, _tokens in supporters}),
            len(supporters),
        )
        second_supporters = ranked[1][1]
        second_rank = (
            len({family for _name, family, _tokens in second_supporters}),
            len(second_supporters),
        )
        if first_rank == second_rank:
            return []
    families = {family for _name, family, _tokens in supporters}
    if len(supporters) < minimum_provider_support:
        return []
    if len(families) < minimum_family_support:
        return []
    if any(re.search(r"\d", token) for token in key) and len(families) < minimum_numeric_family_support:
        return []
    return supporters[0][2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure independently supported candidate-only gap recovery"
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
        candidate_gaps = []
        for name, family, directory in args.candidate_set:
            candidate_result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            _aligned, gaps = _align_to_anchor(
                anchor, _tokens(prediction_tokens(candidate_result))
            )
            candidate_gaps.append((name, family, gaps))
        rows.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "reference": reference,
                "anchor": anchor,
                "candidate_gaps": candidate_gaps,
            }
        )

    configurations = []
    baseline_total = Counter()
    baseline_groups: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        anchor_words = [token.normalized for token in row["anchor"]]
        counts = _errors(row["reference"], anchor_words)
        baseline_total.update(counts)
        baseline_total["reference_words"] += len(row["reference"])
        baseline_groups[row["source_id"]].update(counts)

    for minimum_provider_support in range(2, len(args.candidate_set) + 1):
        for minimum_family_support in range(2, 5):
            totals = Counter()
            groups: dict[str, Counter] = defaultdict(Counter)
            inserted_gap_count = 0
            inserted_word_count = 0
            calls = []
            for row in rows:
                hypothesis: list[RoverToken] = []
                call_gap_count = 0
                call_word_count = 0
                for position in range(len(row["anchor"]) + 1):
                    gap = _best_gap(
                        row["candidate_gaps"],
                        position,
                        minimum_provider_support=minimum_provider_support,
                        minimum_family_support=minimum_family_support,
                        minimum_numeric_family_support=max(3, minimum_family_support),
                    )
                    if gap:
                        hypothesis.extend(gap)
                        call_gap_count += 1
                        call_word_count += len(gap)
                    if position < len(row["anchor"]):
                        hypothesis.append(row["anchor"][position])
                counts = _errors(
                    row["reference"],
                    [token.normalized for token in hypothesis],
                )
                totals.update(counts)
                groups[row["source_id"]].update(counts)
                inserted_gap_count += call_gap_count
                inserted_word_count += call_word_count
                calls.append(
                    {
                        "call_id": row["call_id"],
                        "errors": counts["errors"],
                        "baseline_errors": _errors(
                            row["reference"],
                            [token.normalized for token in row["anchor"]],
                        )["errors"],
                        "inserted_gaps": call_gap_count,
                        "inserted_words": call_word_count,
                    }
                )
            group_deltas = {
                source_id: totals_for_group["errors"]
                - baseline_groups[source_id]["errors"]
                for source_id, totals_for_group in groups.items()
            }
            configurations.append(
                {
                    "minimum_provider_support": minimum_provider_support,
                    "minimum_family_support": minimum_family_support,
                    "errors": totals["errors"],
                    "micro_word_accuracy": round(
                        1 - totals["errors"] / max(1, baseline_total["reference_words"]),
                        6,
                    ),
                    "error_delta": totals["errors"] - baseline_total["errors"],
                    "inserted_gap_count": inserted_gap_count,
                    "inserted_word_count": inserted_word_count,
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
                "reference_words": baseline_total["reference_words"],
                "baseline": dict(baseline_total),
                "safe_improving_configuration_count": len(safe),
                "safe_improving_configurations": safe,
                "configurations": configurations,
                "note": (
                    "Diagnostic only. A configuration is marked safe here only when "
                    "every original source group is non-regressing; representative "
                    "owner Gold remains required for promotion."
                ),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
