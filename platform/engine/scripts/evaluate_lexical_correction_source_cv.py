from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

from azcall.evaluation import evaluate_prediction
from azcall.gold_quality import audit_saved_gold
from azcall.lexical_confusion_corrector import apply_lexical_rules, train_lexical_rules
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.transcript_adjudicator import result_text


def _gold_text(gold: dict) -> str:
    return " ".join(
        str(segment.get("text", "")).strip()
        for segment in sorted(
            gold.get("segments", []), key=lambda item: float(item.get("start", 0.0))
        )
        if str(segment.get("text", "")).strip()
    )


def _errors(prediction: dict, gold: dict) -> tuple[int, int]:
    evaluation = evaluate_prediction(prediction, gold)["word_errors"]
    return (
        sum(int(evaluation.get(key, 0)) for key in ("substitutions", "deletions", "insertions")),
        int(evaluation["reference_words"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Choose lexical correction thresholds by source-group CV"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    candidate_dir = args.candidate_dir.resolve()
    quality = audit_saved_gold(packet, annotator=args.annotator)
    readiness = (
        "ready_for_training_review_call_ids"
        if args.include_revealed
        else "ready_for_blind_evaluation_review_call_ids"
    )
    eligible = set(quality[readiness])
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    rows = []
    for task in tasks:
        call_id = str(task["call_id"])
        if call_id not in eligible:
            continue
        source_id = str(task["source_id"])
        prediction = read_source_verified_json(
            candidate_dir / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Lexical CV candidate",
        )
        raw_gold = json.loads(
            (
                packet / "gold" / "drafts" / args.annotator / f"{call_id}.json"
            ).read_text(encoding="utf-8")
        )
        gold, _audit = normalize_owner_gold(
            raw_gold, allow_revealed_for_training=args.include_revealed
        )
        group = str(
            (task.get("clip_provenance") or {}).get("original_source_id")
            or source_id
        )
        rows.append(
            {
                "call_id": call_id,
                "group": group,
                "gold": gold,
                "gold_text": _gold_text(gold),
                "prediction": prediction,
                "prediction_text": result_text(prediction),
            }
        )
    groups = sorted({row["group"] for row in rows})
    configurations = [
        {
            "min_count": count,
            "min_source_groups": group_count,
            "min_precision": precision,
            "min_token_length": token_length,
        }
        for count, group_count, precision, token_length in product(
            (1, 2, 3), (1, 2, 3), (0.6, 0.75, 0.9, 1.0), (3, 4, 5)
        )
        if count >= group_count
    ]
    baseline_errors = sum(_errors(row["prediction"], row["gold"])[0] for row in rows)
    reference_words = sum(_errors(row["prediction"], row["gold"])[1] for row in rows)
    results = []
    for configuration in configurations:
        corrected_errors = 0
        fold_rows = []
        for heldout in groups:
            training = [
                (row["group"], row["gold_text"], row["prediction_text"])
                for row in rows
                if row["group"] != heldout
            ]
            rules = train_lexical_rules(training, **configuration)
            fold_baseline = 0
            fold_corrected = 0
            for row in rows:
                if row["group"] != heldout:
                    continue
                baseline, _reference = _errors(row["prediction"], row["gold"])
                corrected, _reference = _errors(
                    apply_lexical_rules(row["prediction"], rules), row["gold"]
                )
                fold_baseline += baseline
                fold_corrected += corrected
            corrected_errors += fold_corrected
            fold_rows.append(
                {
                    "heldout_group": heldout,
                    "rule_count": rules["rule_count"],
                    "baseline_errors": fold_baseline,
                    "corrected_errors": fold_corrected,
                    "improvement": fold_baseline - fold_corrected,
                }
            )
        results.append(
            {
                "configuration": configuration,
                "baseline_errors": baseline_errors,
                "corrected_errors": corrected_errors,
                "improvement": baseline_errors - corrected_errors,
                "harmed_group_count": sum(row["improvement"] < 0 for row in fold_rows),
                "improved_group_count": sum(row["improvement"] > 0 for row in fold_rows),
                "folds": fold_rows,
            }
        )
    results.sort(
        key=lambda row: (
            -int(row["improvement"]),
            int(row["harmed_group_count"]),
            -float(row["configuration"]["min_precision"]),
            -int(row["configuration"]["min_source_groups"]),
            -int(row["configuration"]["min_count"]),
            -int(row["configuration"]["min_token_length"]),
        )
    )
    best = results[0]
    report = {
        "schema_version": 1,
        "report_type": "source_group_cross_validated_lexical_correction",
        "packet": str(packet),
        "candidate_dir": str(candidate_dir),
        "call_count": len(rows),
        "source_group_count": len(groups),
        "reference_words": reference_words,
        "baseline_errors": baseline_errors,
        "best": best,
        "configurations": results,
        "gold_used_for_training_and_source_group_cv": True,
        "promotion_allowed": False,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps({"output": str(output), "best": best}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
