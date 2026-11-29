from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from azcall.consensus_pseudo_labels import consensus_tokens, retained_runs
from azcall.evaluation import gold_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor, align_token_confidences
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure Gold precision and coverage of independent-model consensus spans"
        )
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument(
        "--candidate", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--min-votes", action="append", type=int, default=[])
    parser.add_argument("--min-run", action="append", type=int, default=[])
    parser.add_argument(
        "--anchor-min-confidence", action="append", type=float, default=[]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = dict(args.candidate)
    if len(candidates) != len(args.candidate):
        raise ValueError("Candidate labels must be unique")
    if args.anchor not in candidates:
        raise ValueError("The anchor must be one of the candidates")
    names = list(candidates)
    anchor_index = names.index(args.anchor)
    thresholds = sorted(set(args.min_votes or range(2, len(names) + 1)))
    run_lengths = sorted(set(args.min_run or [1, 2, 3, 5]))
    confidence_thresholds = sorted(
        set(args.anchor_min_confidence or [0.0, 0.8, 0.9, 0.95, 0.98])
    )
    if any(not 0.0 <= value <= 1.0 for value in confidence_thresholds):
        raise ValueError("Anchor confidence thresholds must be between zero and one")

    def metric_key(votes: int, confidence: float, run: int) -> str:
        rendered_confidence = str(confidence).replace(".", "_")
        return f"votes_{votes}_confidence_{rendered_confidence}_run_{run}"

    packet = args.packet.resolve()
    quality = audit_saved_gold(packet, annotator=args.annotator)
    readiness = (
        "ready_for_training_review_call_ids"
        if args.include_revealed
        else "ready_for_blind_evaluation_review_call_ids"
    )
    eligible = set(quality[readiness])
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    totals: dict[str, Counter] = {
        metric_key(votes, confidence, run): Counter()
        for votes in thresholds
        for confidence in confidence_thresholds
        for run in run_lengths
    }
    calls = []
    for task in tasks:
        call_id = str(task["call_id"])
        if call_id not in eligible:
            continue
        source_id = str(task["source_id"])
        raw_gold = json.loads(
            (
                packet
                / "gold"
                / "drafts"
                / args.annotator
                / f"{call_id}.json"
            ).read_text(encoding="utf-8")
        )
        gold, _audit = normalize_owner_gold(
            raw_gold, allow_revealed_for_training=args.include_revealed
        )
        reference = [RoverToken(word, word) for word in gold_tokens(gold)]
        results = [
            read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Consensus candidate {name}",
            )
            for name, directory in candidates.items()
        ]
        texts = [result_text(result) for result in results]
        anchor_result = results[anchor_index]
        anchor_word_confidences = [
            (str(word.get("text", "")), word.get("probability"))
            for segment in anchor_result.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
            if str(word.get("text", "")).strip()
        ]
        anchor_confidences, _confidence_exact = align_token_confidences(
            texts[anchor_index], anchor_word_confidences
        )
        call_metrics = {}
        for votes in thresholds:
            selected, anchor = consensus_tokens(
                texts, min_votes=votes, anchor_index=anchor_index
            )
            aligned_gold, _gaps = _align_to_anchor(anchor, reference)
            for confidence in confidence_thresholds:
                confidence_selected = [
                    item
                    if item is not None
                    and anchor_confidences[item.anchor_index] is not None
                    and anchor_confidences[item.anchor_index] >= confidence
                    else None
                    for item in selected
                ]
                for run in run_lengths:
                    retained = retained_runs(
                        confidence_selected, min_run_words=run
                    )
                    correct = sum(
                        aligned_gold[item.anchor_index] is not None
                        and aligned_gold[item.anchor_index].normalized
                        == item.token.normalized
                        for item in retained
                    )
                    key = metric_key(votes, confidence, run)
                    totals[key]["selected_words"] += len(retained)
                    totals[key]["correct_words"] += correct
                    totals[key]["reference_words"] += len(reference)
                    call_metrics[key] = {
                        "selected_words": len(retained),
                        "correct_words": correct,
                    }
        calls.append({"call_id": call_id, "metrics": call_metrics})

    rendered_metrics = {}
    for key, counts in totals.items():
        selected = counts["selected_words"]
        correct = counts["correct_words"]
        reference = counts["reference_words"]
        rendered_metrics[key] = {
            "selected_words": selected,
            "correct_words": correct,
            "incorrect_words": selected - correct,
            "reference_words": reference,
            "selective_precision": _ratio(correct, selected),
            "selected_word_coverage": _ratio(selected, reference),
            "correct_reference_coverage": _ratio(correct, reference),
        }
    report = {
        "schema_version": 1,
        "report_type": "independent_model_consensus_pseudo_label_precision",
        "packet": str(packet),
        "annotator": args.annotator,
        "blind_only": not args.include_revealed,
        "anchor": args.anchor,
        "candidates": [
            {"name": name, "directory": str(directory)}
            for name, directory in candidates.items()
        ],
        "distinct_model_family_count_required": len(candidates),
        "evaluated_call_count": len(calls),
        "metrics": rendered_metrics,
        "calls": calls,
        "gold_used_for_measurement_only": True,
        "gold_used_for_pseudo_label_generation": False,
        "promotion_allowed": False,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps({"output": str(output), **rendered_metrics}, indent=2))


if __name__ == "__main__":
    main()
