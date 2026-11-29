#!/usr/bin/env python
"""Build a public-safe leaderboard from private Gold evaluation aggregates.

The source files stay private.  The generated document contains only model-level
metrics so the dashboard can distinguish measured Gold evidence from proxy data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_EVALUATION_DIR = Path(
    "work/gold-review-targeted-v05-private/evaluation/owner-reviewed-reviewer-a"
)
DEFAULT_OUTPUT = Path("public/data/gold_model_leaderboard.json")


def accuracy_from_wer(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    # WER can exceed 100% when insertions outnumber reference words.  Accuracy
    # is a bounded presentation metric, so avoid publishing a misleading minus value.
    return round(max(0.0, min(100.0, (1 - float(value)) * 100)), 2)


def metric(metrics: dict, name: str) -> float | None:
    entry = metrics.get(name)
    if not isinstance(entry, dict):
        return None
    return accuracy_from_wer(entry.get("mean"))


def micro_word_accuracy(payload: dict) -> tuple[float | None, int, int]:
    errors = 0
    reference_words = 0
    for call in payload.get("calls", []):
        word_errors = call.get("metrics", {}).get("word_errors")
        if not isinstance(word_errors, dict):
            continue
        errors += sum(
            int(word_errors.get(name, 0))
            for name in ("substitutions", "deletions", "insertions")
        )
        reference_words += int(word_errors.get("reference_words", 0))
    if reference_words <= 0:
        return None, errors, reference_words
    accuracy = round(
        max(0.0, min(100.0, (1 - errors / reference_words) * 100)), 2
    )
    return accuracy, errors, reference_words


def build_leaderboard(evaluation_dir: Path) -> dict:
    rows: list[dict] = []
    for metrics_path in evaluation_dir.glob("*/metrics.json"):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        aggregate = payload.get("aggregate", {})
        metrics = aggregate.get("metrics", {})
        word_accuracy, word_errors, reference_words = micro_word_accuracy(payload)
        if word_accuracy is None:
            continue
        calls = payload.get("calls", [])
        temporal_metrics_calibrated = bool(calls) and all(
            "coarse_timing_excluded_sec"
            in call.get("metrics", {}).get("diarization", {})
            for call in calls
        )
        rows.append(
            {
                "model": str(payload.get("model", metrics_path.parent.name)),
                "word_accuracy": word_accuracy,
                "mean_call_word_accuracy": metric(metrics, "wer"),
                "word_errors": word_errors,
                "reference_words": reference_words,
                "speaker_attributed_accuracy": metric(metrics, "speaker_attributed_wer"),
                "clear_speech_accuracy": metric(metrics, "clear_speech_wer"),
                "overlap_accuracy": (
                    metric(metrics, "overlap_wer")
                    if temporal_metrics_calibrated
                    else None
                ),
                "numeric_accuracy": metric(metrics, "numeric_entity_error_rate"),
                "non_overlap_role_accuracy": (
                    metric(metrics, "non_overlap_diarization_error_rate")
                    if temporal_metrics_calibrated
                    else None
                ),
                "temporal_metrics_calibrated": temporal_metrics_calibrated,
                "call_count": aggregate.get("call_count", 0),
                "source": metrics_path.parent.name,
            }
        )

    rows.sort(
        key=lambda row: (
            row["word_accuracy"],
            row["temporal_metrics_calibrated"],
            row["non_overlap_role_accuracy"] or -1.0,
            row["speaker_attributed_accuracy"] or -1.0,
            row["clear_speech_accuracy"] or -1.0,
        ),
        reverse=True,
    )
    return {
        "schema_version": 1,
        "metric_status": "private_owner_gold_diagnostic_only",
        "evaluation_scope": "30 targeted cross-model-disagreement clips; not representative production traffic",
        "ranking_metric": "micro_word_accuracy",
        "gold_standard": "owner_reviewed_single_annotator",
        "promotion_status": "not_promoted",
        "leaderboard": rows[:10],
        "experiment_count": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = build_leaderboard(args.evaluation_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {payload['experiment_count']} evaluated variants")


if __name__ == "__main__":
    main()
