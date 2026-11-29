from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from azcall.evaluation import edit_counts, evaluation_words, prediction_tokens


def _accuracy(errors: int, reference_words: int) -> float | None:
    if reference_words <= 0:
        return None
    return round(1.0 - errors / reference_words, 6)


def _summary(rows: list[dict]) -> dict:
    totals = Counter()
    accuracies: list[float] = []
    for row in rows:
        totals.update(row["edits"])
        if row["reference_words"]:
            accuracies.append(1.0 - row["errors"] / row["reference_words"])
    return {
        "clip_count": len(rows),
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "reference_words": totals["reference_words"],
        "substitutions": totals["substitutions"],
        "deletions": totals["deletions"],
        "insertions": totals["insertions"],
        "errors": totals["errors"],
        "micro_word_accuracy": _accuracy(totals["errors"], totals["reference_words"]),
        "median_clip_word_accuracy": (
            round(median(accuracies), 6) if accuracies else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a private segment benchmark without exporting transcript text"
    )
    parser.add_argument("benchmark")
    parser.add_argument("predictions")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    benchmark = Path(args.benchmark).resolve()
    predictions = Path(args.predictions).resolve()
    manifest = json.loads((benchmark / "tasks.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for task in manifest.get("calls", []):
        call_id = str(task["call_id"])
        reference = json.loads(
            (benchmark / task["reference_file"]).read_text(encoding="utf-8")
        )
        prediction_path = predictions / f"{call_id}.json"
        if not prediction_path.is_file():
            raise ValueError(f"Prediction is missing {call_id}.json")
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        if prediction.get("source_id") != reference.get("source_id"):
            raise ValueError(f"Prediction source mismatch for {call_id}")
        reference_words = list(reference.get("evaluation_words", []))
        if not reference_words:
            reference_words = evaluation_words(str(reference.get("text", "")))
        hypothesis_words = prediction_tokens(prediction)
        edits = edit_counts(reference_words, hypothesis_words)
        errors = edits.substitutions + edits.deletions + edits.insertions
        rows.append(
            {
                "call_id": call_id,
                "source_call_id": str(task.get("source_call_id", "unknown")),
                "audio_duration_sec": float(task.get("audio_duration_sec", 0.0)),
                "reference_words": len(reference_words),
                "errors": errors,
                "edits": {
                    "substitutions": edits.substitutions,
                    "deletions": edits.deletions,
                    "insertions": edits.insertions,
                    "errors": errors,
                    "reference_words": len(reference_words),
                },
            }
        )

    by_source: dict[str, list[dict]] = defaultdict(list)
    by_duration: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[row["source_call_id"]].append(row)
        duration = row["audio_duration_sec"]
        band = "under_1_sec" if duration < 1 else "1_to_3_sec" if duration < 3 else "3_sec_and_over"
        by_duration[band].append(row)
    report = {
        "schema_version": 1,
        "private": True,
        "benchmark_type": manifest.get("benchmark_type"),
        "model": args.model_label,
        "aggregate": _summary(rows),
        "duration_bands": {
            name: _summary(group) for name, group in sorted(by_duration.items())
        },
        "source_groups": {
            name: _summary(group) for name, group in sorted(by_source.items())
        },
        "accuracy_status": "diagnostic_only_source_group_holdout_required",
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
