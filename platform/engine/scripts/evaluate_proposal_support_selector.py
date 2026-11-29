from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from azcall.evaluation import edit_counts, gold_tokens, prediction_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor


@dataclass(frozen=True)
class Policy:
    minimum_provider_support: int
    minimum_family_support: int
    minimum_provider_margin: int
    change_mode: str
    require_supporter: str | None

    @property
    def key(self) -> str:
        required = self.require_supporter or "any"
        return (
            f"providers={self.minimum_provider_support};"
            f"families={self.minimum_family_support};"
            f"margin={self.minimum_provider_margin};"
            f"mode={self.change_mode};required={required}"
        )


def _support_directory(value: str) -> tuple[str, str, Path]:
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


def _key(token: RoverToken | None) -> str | None:
    return None if token is None else token.normalized


def _counts(reference: list[str], hypothesis: list[str]) -> Counter:
    edits = edit_counts(reference, hypothesis)
    return Counter(
        substitutions=edits.substitutions,
        deletions=edits.deletions,
        insertions=edits.insertions,
        errors=edits.substitutions + edits.deletions + edits.insertions,
    )


def _select_proposal(
    current_key: str,
    proposal_key: str | None,
    supporters: list[tuple[str, str]],
    current_supporters: list[tuple[str, str]],
    policy: Policy,
) -> str | None:
    if proposal_key == current_key:
        return current_key
    if current_key.startswith("num:") or (
        proposal_key is not None and proposal_key.startswith("num:")
    ):
        return current_key
    if proposal_key is None and policy.change_mode not in {"both", "deletions"}:
        return current_key
    if proposal_key is not None and policy.change_mode not in {
        "both",
        "substitutions",
    }:
        return current_key
    families = {family for _name, family in supporters}
    if len(supporters) < policy.minimum_provider_support:
        return current_key
    if len(families) < policy.minimum_family_support:
        return current_key
    if len(supporters) - len(current_supporters) < policy.minimum_provider_margin:
        return current_key
    if policy.require_supporter and not any(
        name == policy.require_supporter for name, _family in supporters
    ):
        return current_key
    return proposal_key


def _hypothesis(row: dict, policy: Policy) -> tuple[list[str], int]:
    hypothesis: list[str] = []
    changes = 0
    for position, current in enumerate(row["anchor"]):
        current_key = current.normalized
        proposal_key = _key(row["proposal"][position])
        supporters = [
            (name, family)
            for name, family, alignment in row["supports"]
            if _key(alignment[position]) == proposal_key
        ]
        current_supporters = [
            (name, family)
            for name, family, alignment in row["supports"]
            if _key(alignment[position]) == current_key
        ]
        selected = _select_proposal(
            current_key,
            proposal_key,
            supporters,
            current_supporters,
            policy,
        )
        changes += int(selected != current_key)
        if selected is not None:
            hypothesis.append(selected)
    return hypothesis, changes


def _evaluate(rows: list[dict], policy: Policy) -> dict:
    totals = Counter()
    baseline = Counter()
    group_errors: dict[str, Counter] = defaultdict(Counter)
    baseline_group_errors: dict[str, Counter] = defaultdict(Counter)
    calls = []
    for row in rows:
        hypothesis, changes = _hypothesis(row, policy)
        counts = _counts(row["reference"], hypothesis)
        baseline_counts = _counts(
            row["reference"], [token.normalized for token in row["anchor"]]
        )
        totals.update(counts)
        baseline.update(baseline_counts)
        group_errors[row["source_group"]].update(counts)
        baseline_group_errors[row["source_group"]].update(baseline_counts)
        totals["changes"] += changes
        totals["reference_words"] += len(row["reference"])
        calls.append(
            {
                "call_id": row["call_id"],
                "errors": counts["errors"],
                "baseline_errors": baseline_counts["errors"],
                "changes": changes,
            }
        )
    group_deltas = {
        group: group_errors[group]["errors"]
        - baseline_group_errors[group]["errors"]
        for group in baseline_group_errors
    }
    words = totals["reference_words"]
    return {
        "policy": policy.key,
        "errors": totals["errors"],
        "micro_word_accuracy": round(1 - totals["errors"] / max(1, words), 6),
        "baseline_errors": baseline["errors"],
        "error_delta": totals["errors"] - baseline["errors"],
        "changes": totals["changes"],
        "regressed_source_groups": sum(delta > 0 for delta in group_deltas.values()),
        "improved_source_groups": sum(delta < 0 for delta in group_deltas.values()),
        "group_error_deltas": group_deltas,
        "calls": calls,
    }


def _policies(supports: list[tuple[str, str, Path]]) -> list[Policy]:
    maximum_providers = min(3, len(supports))
    maximum_families = min(3, len({family for _name, family, _path in supports}))
    required_supporters: list[str | None] = [None]
    if any(name == "production" for name, _family, _path in supports):
        required_supporters.append("production")
    return [
        Policy(providers, families, margin, mode, required)
        for providers in range(1, maximum_providers + 1)
        for families in range(1, maximum_families + 1)
        for margin in (0, 1)
        for mode in ("both", "deletions", "substitutions")
        for required in required_supporters
        if families <= providers
    ]


def _rank(result: dict) -> tuple:
    return (
        result["errors"],
        result["regressed_source_groups"],
        -result["improved_source_groups"],
        result["changes"],
        result["policy"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether independent providers can safely approve changes "
            "from one preprocessed-audio proposal"
        )
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--proposal-dir", required=True)
    parser.add_argument("--owner-reviewer", default="owner")
    parser.add_argument(
        "--support-set", action="append", type=_support_directory, required=True
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    proposal_root = Path(args.proposal_dir).resolve()
    draft_gold_root = packet / "gold" / "drafts" / args.owner_reviewer
    use_owner_drafts = draft_gold_root.is_dir()
    gold_root = (
        draft_gold_root
        if use_owner_drafts
        else packet / "gold" / "owner-reviewed" / args.owner_reviewer
    )
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))[
        "calls"
    ]
    if use_owner_drafts:
        quality = audit_saved_gold(packet, annotator=args.owner_reviewer)
        eligible = set(quality["ready_for_blind_evaluation_review_call_ids"])
        tasks = [call for call in tasks if str(call["call_id"]) in eligible]

    rows = []
    for raw in tasks:
        call_id = str(raw["call_id"])
        source_id = str(raw.get("source_id") or "")
        source_group = str(
            raw.get("clip_provenance", {}).get("original_source_id") or source_id
        )
        gold = read_source_verified_json(
            gold_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Gold",
        )
        if use_owner_drafts:
            gold, _audit = normalize_owner_gold(gold)
        anchor_result = read_source_verified_json(
            anchor_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Anchor prediction",
        )
        proposal_result = read_source_verified_json(
            proposal_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Proposal prediction",
        )
        anchor = _tokens(prediction_tokens(anchor_result))
        proposal, _proposal_gaps = _align_to_anchor(
            anchor, _tokens(prediction_tokens(proposal_result))
        )
        supports = []
        for name, family, directory in args.support_set:
            result = read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Support prediction {name}",
            )
            alignment, _gaps = _align_to_anchor(
                anchor, _tokens(prediction_tokens(result))
            )
            supports.append((name, family, alignment))
        rows.append(
            {
                "call_id": call_id,
                "source_group": source_group,
                "reference": gold_tokens(gold),
                "anchor": anchor,
                "proposal": proposal,
                "supports": supports,
            }
        )

    policies = _policies(args.support_set)
    global_results = sorted((_evaluate(rows, policy) for policy in policies), key=_rank)
    globally_safe = [
        result
        for result in global_results
        if result["error_delta"] < 0 and result["regressed_source_groups"] == 0
    ]

    source_groups = sorted({row["source_group"] for row in rows})
    cv_counts = Counter()
    cv_baseline = Counter()
    cv_selected = Counter()
    cv_group_deltas = {}
    cv_calls = []
    policy_by_key = {policy.key: policy for policy in policies}
    for held_out in source_groups:
        train_rows = [row for row in rows if row["source_group"] != held_out]
        held_out_rows = [row for row in rows if row["source_group"] == held_out]
        train_results = sorted(
            (_evaluate(train_rows, policy) for policy in policies), key=_rank
        )
        train_safe = [
            result
            for result in train_results
            if result["error_delta"] < 0
            and result["regressed_source_groups"] == 0
            and result["improved_source_groups"] >= 2
        ]
        selected = train_safe[0] if train_safe else None
        if selected is None:
            policy = None
            held_out_result = {
                "errors": 0,
                "baseline_errors": 0,
                "changes": 0,
                "calls": [],
            }
            for row in held_out_rows:
                counts = _counts(
                    row["reference"],
                    [token.normalized for token in row["anchor"]],
                )
                held_out_result["errors"] += counts["errors"]
                held_out_result["baseline_errors"] += counts["errors"]
                held_out_result["calls"].append(
                    {
                        "call_id": row["call_id"],
                        "errors": counts["errors"],
                        "baseline_errors": counts["errors"],
                        "changes": 0,
                    }
                )
            selected_key = "anchor_fallback"
        else:
            selected_key = selected["policy"]
            policy = policy_by_key[selected_key]
            held_out_result = _evaluate(held_out_rows, policy)
        cv_selected[selected_key] += 1
        cv_counts["errors"] += held_out_result["errors"]
        cv_baseline["errors"] += held_out_result["baseline_errors"]
        cv_counts["changes"] += held_out_result["changes"]
        cv_group_deltas[held_out] = (
            held_out_result["errors"] - held_out_result["baseline_errors"]
        )
        cv_calls.extend(held_out_result["calls"])

    reference_words = sum(len(row["reference"]) for row in rows)
    cv_report = {
        "errors": cv_counts["errors"],
        "micro_word_accuracy": round(
            1 - cv_counts["errors"] / max(1, reference_words), 6
        ),
        "baseline_errors": cv_baseline["errors"],
        "error_delta": cv_counts["errors"] - cv_baseline["errors"],
        "changes": cv_counts["changes"],
        "regressed_source_groups": sum(
            delta > 0 for delta in cv_group_deltas.values()
        ),
        "improved_source_groups": sum(
            delta < 0 for delta in cv_group_deltas.values()
        ),
        "group_error_deltas": cv_group_deltas,
        "selected_policy_counts": dict(cv_selected),
        "calls": sorted(cv_calls, key=lambda row: row["call_id"]),
    }
    production_gate_passed = (
        cv_report["error_delta"] <= -3
        and cv_report["regressed_source_groups"] == 0
        and cv_report["improved_source_groups"] >= 2
    )
    report = {
        "schema_version": 1,
        "report_type": "proposal_support_selector_source_cv",
        "diagnostic_only": True,
        "call_count": len(rows),
        "source_group_count": len(source_groups),
        "reference_words": reference_words,
        "anchor_directory": str(anchor_root),
        "proposal_directory": str(proposal_root),
        "supports": [
            {"name": name, "family": family, "directory": str(directory)}
            for name, family, directory in args.support_set
        ],
        "configuration_count": len(policies),
        "globally_best": global_results[0],
        "globally_safe_improving_configuration_count": len(globally_safe),
        "globally_safe_best": globally_safe[0] if globally_safe else None,
        "leave_one_source_group_out": cv_report,
        "production_gate": {
            "passed": production_gate_passed,
            "decision": "promote" if production_gate_passed else "retain_anchor",
            "requirements": {
                "minimum_error_reduction": 3,
                "maximum_regressed_source_groups": 0,
                "minimum_improved_source_groups": 2,
            },
        },
        "note": (
            "Gold is used only to score predetermined policies and to select a "
            "policy on non-held-out source groups. Numeric changes and proposal "
            "gap insertions are deliberately disabled."
        ),
    }
    rendered = json.dumps(report, ensure_ascii=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
