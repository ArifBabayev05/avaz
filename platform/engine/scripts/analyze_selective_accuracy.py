from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from azcall.evaluation import gold_tokens
from azcall.production_ensemble import (
    PRODUCTION_SELECTOR_CURRENT_BIAS,
    PRODUCTION_SELECTOR_NULL_BIAS,
    PRODUCTION_SELECTOR_WEIGHTS,
)
from azcall.rover import (
    RoverToken,
    _align_to_anchor,
    align_token_confidences,
    tokenize,
)
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _gold_tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure held-out precision/coverage for ensemble word confidence"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--timing-prediction-dir")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--target-training-precision", type=float, default=0.88)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.candidate_set) != len(PRODUCTION_SELECTOR_WEIGHTS):
        raise ValueError("Candidate count must match production selector weights")

    packet = Path(args.packet).resolve()
    prediction_root = Path(args.prediction_dir).resolve()
    timing_root = (
        Path(args.timing_prediction_dir).resolve()
        if args.timing_prediction_dir
        else None
    )
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    slots_by_group = defaultdict(list)
    reference_by_group = defaultdict(int)
    missing_by_group = defaultdict(int)

    for task in tasks:
        call_id = str(task["call_id"])
        group = str(
            task.get("clip_provenance", {}).get("original_source_id")
            or task["source_id"]
        )
        reference = gold_tokens(
            json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        )
        reference_by_group[group] += len(reference)
        prediction = json.loads(
            (prediction_root / f"{call_id}.json").read_text(encoding="utf-8")
        )
        anchor = tokenize(result_text(prediction))
        aligned_gold, gold_gaps = _align_to_anchor(anchor, _gold_tokens(reference))
        missing_by_group[group] += sum(len(tokens) for tokens in gold_gaps.values())

        timing_confidences: list[float | None] = [None] * len(anchor)
        if timing_root is not None:
            timing = json.loads(
                (timing_root / f"{call_id}.json").read_text(encoding="utf-8")
            )
            timing_text = result_text(timing)
            word_confidences = [
                (str(word.get("text", "")), word.get("probability"))
                for segment in timing.get("transcript", {}).get("segments", [])
                for word in segment.get("words", [])
            ]
            provider_confidences, _exact = align_token_confidences(
                timing_text, word_confidences
            )
            timing_tokens = tokenize(timing_text)
            indexed_timing = [
                RoverToken(str(index), token.normalized)
                for index, token in enumerate(timing_tokens)
            ]
            aligned_timing, _timing_gaps = _align_to_anchor(
                anchor, indexed_timing
            )
            timing_confidences = [
                provider_confidences[int(token.text)]
                if token is not None
                and token.normalized == anchor[index].normalized
                else None
                for index, token in enumerate(aligned_timing)
            ]

        alignments = []
        for _name, directory in args.candidate_set:
            candidate = tokenize(
                result_text(
                    json.loads(
                        (directory / f"{call_id}.json").read_text(encoding="utf-8")
                    )
                )
            )
            aligned, _gaps = _align_to_anchor(anchor, candidate)
            alignments.append(aligned)

        for position, current in enumerate(anchor):
            vote_scores = defaultdict(float)
            supporters = 0
            for aligned, weight in zip(alignments, PRODUCTION_SELECTOR_WEIGHTS):
                token = aligned[position]
                key = None if token is None else token.normalized
                vote_scores[key] += weight
                supporters += int(key == current.normalized)
            selected_score = (
                vote_scores[current.normalized] + PRODUCTION_SELECTOR_CURRENT_BIAS
            )
            competitor_scores = [
                score + (PRODUCTION_SELECTOR_NULL_BIAS if key is None else 0.0)
                for key, score in vote_scores.items()
                if key != current.normalized
            ]
            margin = selected_score - max(competitor_scores or [0.0])
            target = aligned_gold[position]
            slots_by_group[group].append(
                {
                    "call_id": call_id,
                    "support": supporters,
                    "agreement": vote_scores[current.normalized]
                    / sum(PRODUCTION_SELECTOR_WEIGHTS),
                    "margin": margin,
                    "timing_confidence": timing_confidences[position],
                    "correct": bool(
                        target is not None
                        and target.normalized == current.normalized
                    ),
                }
            )

    configurations = []
    for support in range(1, len(PRODUCTION_SELECTOR_WEIGHTS) + 1):
        for agreement in (0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
            for margin in (-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                for timing_confidence in (
                    (None, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
                    if timing_root is not None
                    else (None,)
                ):
                    configurations.append(
                        (support, agreement, margin, timing_confidence)
                    )

    def accepted(configuration, slots):
        support, agreement, margin, timing_confidence = configuration
        return [
            slot
            for slot in slots
            if slot["support"] >= support
            and slot["agreement"] >= agreement
            and slot["margin"] >= margin
            and (
                timing_confidence is None
                or (
                    slot["timing_confidence"] is not None
                    and slot["timing_confidence"] >= timing_confidence
                )
            )
        ]

    groups = sorted(slots_by_group)
    heldout_rows = []
    totals = defaultdict(int)
    for heldout in groups:
        training_slots = [
            slot
            for group in groups
            if group != heldout
            for slot in slots_by_group[group]
        ]
        eligible = []
        for configuration in configurations:
            selected = accepted(configuration, training_slots)
            if not selected:
                continue
            precision = sum(slot["correct"] for slot in selected) / len(selected)
            if precision >= args.target_training_precision:
                eligible.append((configuration, len(selected), precision))
        if eligible:
            configuration, training_count, training_precision = max(
                eligible,
                key=lambda row: (
                    row[1],
                    row[2],
                    -row[0][0],
                    -row[0][1],
                    -row[0][2],
                ),
            )
        else:
            configuration = None
            training_count = 0
            training_precision = 0.0
        test_selected = (
            accepted(configuration, slots_by_group[heldout])
            if configuration is not None
            else []
        )
        correct = sum(slot["correct"] for slot in test_selected)
        totals["accepted"] += len(test_selected)
        totals["correct"] += correct
        totals["reference"] += reference_by_group[heldout]
        totals["missing"] += missing_by_group[heldout]
        heldout_rows.append(
            {
                "group": heldout,
                "configuration": (
                    {
                        "support": configuration[0],
                        "agreement": configuration[1],
                        "margin": configuration[2],
                        "timing_confidence": configuration[3],
                    }
                    if configuration is not None
                    else None
                ),
                "training_accepted": training_count,
                "training_precision": round(training_precision, 6),
                "test_accepted": len(test_selected),
                "test_correct": correct,
                "test_precision": (
                    round(correct / len(test_selected), 6)
                    if test_selected
                    else None
                ),
                "reference_words": reference_by_group[heldout],
                "missing_gold_gap_words": missing_by_group[heldout],
            }
        )

    all_slots = [slot for slots in slots_by_group.values() for slot in slots]
    curves = []
    for configuration in configurations:
        selected = accepted(configuration, all_slots)
        if not selected:
            continue
        correct = sum(slot["correct"] for slot in selected)
        curves.append(
            {
                "support": configuration[0],
                "agreement": configuration[1],
                "margin": configuration[2],
                "timing_confidence": configuration[3],
                "accepted": len(selected),
                "precision": round(correct / len(selected), 6),
                "reference_coverage": round(
                    len(selected) / sum(reference_by_group.values()), 6
                ),
                "correct_reference_coverage": round(
                    correct / sum(reference_by_group.values()), 6
                ),
            }
        )
    report = {
        "schema_version": 1,
        "reference_words": sum(reference_by_group.values()),
        "predicted_slots": len(all_slots),
        "missing_gold_gap_words": sum(missing_by_group.values()),
        "target_training_precision": args.target_training_precision,
        "timing_confidence_source": (
            str(timing_root) if timing_root is not None else None
        ),
        "source_group_heldout": {
            "accepted": totals["accepted"],
            "correct": totals["correct"],
            "precision": round(totals["correct"] / max(1, totals["accepted"]), 6),
            "reference_coverage": round(
                totals["accepted"] / max(1, totals["reference"]), 6
            ),
            "correct_reference_coverage": round(
                totals["correct"] / max(1, totals["reference"]), 6
            ),
            "folds": heldout_rows,
        },
        "global_curve_diagnostic_only": sorted(
            curves,
            key=lambda row: (row["precision"], row["accepted"]),
            reverse=True,
        ),
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "global_curve_diagnostic_only"},
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
