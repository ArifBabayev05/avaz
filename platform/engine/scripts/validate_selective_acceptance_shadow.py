from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from azcall.evaluation import gold_tokens
from azcall.owner_gold import normalize_owner_gold
from azcall.rover import RoverToken, _align_to_anchor
from azcall.selective_acceptance import (
    SELECTIVE_ACCEPTANCE_STRATEGY_VERSION,
    SelectiveAcceptanceConfig,
    build_selective_acceptance_shadow,
)


CONFIDENCE_GRID = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _eligible_call_ids(report_path: Path) -> list[str]:
    report = _load_json(report_path)
    call_ids = report.get("eligible_call_ids")
    if not isinstance(call_ids, list) or not call_ids:
        raise ValueError(f"No eligible_call_ids in {report_path}")
    return [str(call_id) for call_id in call_ids]


def _wilson_interval(correct: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    probability = correct / total
    denominator = 1.0 + z * z / total
    center = (probability + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _dataset_slots(
    *,
    packet: Path,
    anchor_directory: Path,
    candidate_directories: Sequence[Path],
    timing_directory: Path,
    reviewer: str,
    call_ids: Sequence[str],
    config: SelectiveAcceptanceConfig,
) -> tuple[list[dict], dict[str, int], int]:
    tasks = {
        str(task["call_id"]): task
        for task in _load_json(packet / "tasks.json")["calls"]
    }
    slots: list[dict] = []
    reference_by_group: dict[str, int] = defaultdict(int)
    missing_gold_gap_words = 0
    for call_id in call_ids:
        task = tasks[call_id]
        group = str(
            task.get("clip_provenance", {}).get("original_source_id")
            or task["source_id"]
        )
        raw_gold = _load_json(
            packet / "gold" / "drafts" / reviewer / f"{call_id}.json"
        )
        gold, _audit = normalize_owner_gold(raw_gold)
        reference = [RoverToken(word, word) for word in gold_tokens(gold)]
        reference_by_group[group] += len(reference)

        anchor = _load_json(anchor_directory / f"{call_id}.json")
        candidates = [
            _load_json(directory / f"{call_id}.json")
            for directory in candidate_directories
        ]
        timing = _load_json(timing_directory / f"{call_id}.json")
        shadow = build_selective_acceptance_shadow(
            anchor_result=anchor,
            candidate_results=candidates,
            timing_result=timing,
            config=config,
        )
        anchor_tokens = [
            RoverToken(str(word["index"]), str(word["evaluation_token"]))
            for word in shadow["words"]
        ]
        aligned_gold, gold_gaps = _align_to_anchor(anchor_tokens, reference)
        missing_gold_gap_words += sum(len(tokens) for tokens in gold_gaps.values())
        for word, target in zip(shadow["words"], aligned_gold):
            slots.append(
                {
                    "call_id": call_id,
                    "group": group,
                    "accepted": bool(word["high_confidence_shadow"]),
                    "correct": bool(
                        target is not None
                        and target.normalized == word["evaluation_token"]
                    ),
                }
            )
    return slots, dict(reference_by_group), missing_gold_gap_words


def _metrics(slots: Sequence[dict], reference_by_group: dict[str, int]) -> dict:
    selected = [slot for slot in slots if slot["accepted"]]
    correct = sum(slot["correct"] for slot in selected)
    reference_words = sum(reference_by_group.values())
    lower, upper = _wilson_interval(correct, len(selected))
    groups = []
    for group, group_reference_words in sorted(reference_by_group.items()):
        group_selected = [
            slot
            for slot in selected
            if slot["group"] == group
        ]
        group_correct = sum(slot["correct"] for slot in group_selected)
        groups.append(
            {
                "group": group,
                "reference_words": group_reference_words,
                "accepted": len(group_selected),
                "correct": group_correct,
                "precision": (
                    round(group_correct / len(group_selected), 6)
                    if group_selected
                    else None
                ),
                "reference_coverage": round(
                    len(group_selected) / max(1, group_reference_words), 6
                ),
            }
        )
    stable_groups = [group for group in groups if group["accepted"] >= 5]
    return {
        "reference_words": reference_words,
        "anchor_slots": len(slots),
        "accepted": len(selected),
        "correct": correct,
        "precision": round(correct / max(1, len(selected)), 6),
        "precision_wilson_95pct": {
            "lower": round(lower, 6),
            "upper": round(upper, 6),
        },
        "reference_coverage": round(
            len(selected) / max(1, reference_words), 6
        ),
        "source_group_summary": {
            "total": len(groups),
            "with_at_least_five_accepted": len(stable_groups),
            "below_85pct_precision": sum(
                float(group["precision"]) < 0.85 for group in stable_groups
            ),
            "minimum_precision": (
                min(float(group["precision"]) for group in stable_groups)
                if stable_groups
                else None
            ),
        },
        "source_groups": groups,
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate a fail-closed word-acceptance shadow and apply it to a "
            "separate validation packet"
        )
    )
    for prefix in ("calibration", "validation"):
        parser.add_argument(f"--{prefix}-packet", required=True)
        parser.add_argument(f"--{prefix}-anchor", required=True)
        parser.add_argument(
            f"--{prefix}-candidate", action="append", required=True
        )
        parser.add_argument(f"--{prefix}-timing", required=True)
        parser.add_argument(f"--{prefix}-reviewer", required=True)
        parser.add_argument(f"--{prefix}-eligible-report", required=True)
    parser.add_argument("--target-calibration-precision", type=float, default=0.88)
    parser.add_argument("--minimum-calibration-accepted", type=int, default=50)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    calibration_candidates = [
        Path(value).resolve() for value in args.calibration_candidate
    ]
    validation_candidates = [
        Path(value).resolve() for value in args.validation_candidate
    ]
    if len(calibration_candidates) != len(validation_candidates):
        raise ValueError("Calibration and validation candidate counts must match")
    if not 0.0 < args.target_calibration_precision <= 1.0:
        raise ValueError("target-calibration-precision must be in (0, 1]")
    if args.minimum_calibration_accepted <= 0:
        raise ValueError("minimum-calibration-accepted must be positive")

    configurations = [
        SelectiveAcceptanceConfig(
            expected_candidate_count=len(calibration_candidates),
            minimum_support=support,
            minimum_timing_confidence=confidence,
        )
        for support in range(1, len(calibration_candidates) + 1)
        for confidence in CONFIDENCE_GRID
    ]
    calibration_rows = []
    for config in configurations:
        slots, references, missing = _dataset_slots(
            packet=Path(args.calibration_packet).resolve(),
            anchor_directory=Path(args.calibration_anchor).resolve(),
            candidate_directories=calibration_candidates,
            timing_directory=Path(args.calibration_timing).resolve(),
            reviewer=args.calibration_reviewer,
            call_ids=_eligible_call_ids(
                Path(args.calibration_eligible_report).resolve()
            ),
            config=config,
        )
        metrics = _metrics(slots, references)
        calibration_rows.append((config, metrics, missing))

    eligible = [
        row
        for row in calibration_rows
        if row[1]["accepted"] >= args.minimum_calibration_accepted
        and row[1]["precision"] >= args.target_calibration_precision
    ]
    if not eligible:
        raise RuntimeError("No selective-acceptance configuration passed calibration")
    selected_config, calibration_metrics, calibration_missing = max(
        eligible,
        key=lambda row: (
            row[1]["reference_coverage"],
            row[1]["precision"],
            row[0].minimum_support,
            row[0].minimum_timing_confidence,
        ),
    )

    validation_slots, validation_references, validation_missing = _dataset_slots(
        packet=Path(args.validation_packet).resolve(),
        anchor_directory=Path(args.validation_anchor).resolve(),
        candidate_directories=validation_candidates,
        timing_directory=Path(args.validation_timing).resolve(),
        reviewer=args.validation_reviewer,
        call_ids=_eligible_call_ids(Path(args.validation_eligible_report).resolve()),
        config=selected_config,
    )
    validation_metrics = _metrics(validation_slots, validation_references)
    aggregate_gate_passed = bool(
        validation_metrics["accepted"] >= 100
        and validation_metrics["reference_coverage"] >= 0.2
        and validation_metrics["precision"] >= 0.85
        and validation_metrics["precision_wilson_95pct"]["lower"] >= 0.85
    )
    source_robustness_passed = bool(
        validation_metrics["source_group_summary"]["below_85pct_precision"] == 0
    )
    report = {
        "schema_version": 1,
        "strategy": SELECTIVE_ACCEPTANCE_STRATEGY_VERSION,
        "status": (
            "shadow_aggregate_pass_source_robustness_fail"
            if aggregate_gate_passed and not source_robustness_passed
            else "shadow_validation_pass"
            if aggregate_gate_passed and source_robustness_passed
            else "shadow_validation_fail"
        ),
        "selected_for_production": False,
        "overall_transcript_promotion_allowed": False,
        "configuration": {
            "expected_candidate_count": selected_config.expected_candidate_count,
            "minimum_support": selected_config.minimum_support,
            "minimum_timing_confidence": (
                selected_config.minimum_timing_confidence
            ),
        },
        "calibration": {
            **calibration_metrics,
            "missing_gold_gap_words": calibration_missing,
        },
        "validation": {
            **validation_metrics,
            "missing_gold_gap_words": validation_missing,
        },
        "gates": {
            "aggregate_gate_passed": aggregate_gate_passed,
            "source_robustness_passed": source_robustness_passed,
        },
        "limitations": [
            "The marker covers only accepted anchor-token positions, not missing words.",
            "Aggregate precision does not guarantee every source or call is above 85%.",
            "The validation corpus has been used elsewhere in project research and is not a final untouched production holdout.",
            "This shadow metadata does not alter or certify the production transcript.",
        ],
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "configuration": report["configuration"],
                "calibration": {
                    key: value
                    for key, value in report["calibration"].items()
                    if key != "source_groups"
                },
                "validation": {
                    key: value
                    for key, value in report["validation"].items()
                    if key != "source_groups"
                },
                "gates": report["gates"],
                "output": str(destination),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
