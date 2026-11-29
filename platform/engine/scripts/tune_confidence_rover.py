from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words, gold_tokens
from azcall.rover import (
    align_token_confidences,
    fuse,
    fuse_confidence_weighted,
)
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _token_confidences(result: dict) -> tuple[list[float | None], bool]:
    segments = result.get("transcript", {}).get("segments", [])
    word_confidences = []
    for segment in segments:
        for word in segment.get("words", []):
            probability = word.get("probability")
            confidence = float(probability) if probability is not None else None
            word_confidences.append((str(word.get("text", "")), confidence))
    return align_token_confidences(result_text(result), word_confidences)


@dataclass(frozen=True)
class Configuration:
    default_confidence: float
    confidence_floor: float
    confidence_exponent: float
    null_confidence: float


def _configuration_key(config: Configuration) -> str:
    return (
        f"default={config.default_confidence:g};floor={config.confidence_floor:g};"
        f"exponent={config.confidence_exponent:g};null={config.null_confidence:g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-validate confidence-aware ROVER parameters"
    )
    parser.add_argument("packet")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--weights", nargs="+", type=float, required=True)
    parser.add_argument(
        "--default-confidence", nargs="+", type=float, default=[0.75, 0.85, 0.95]
    )
    parser.add_argument(
        "--confidence-floor", nargs="+", type=float, default=[0.0, 0.3, 0.5]
    )
    parser.add_argument(
        "--confidence-exponent", nargs="+", type=float, default=[1.0, 2.0]
    )
    parser.add_argument(
        "--null-confidence", nargs="+", type=float, default=[0.8, 1.0]
    )
    args = parser.parse_args()
    if len(args.candidate_set) < 3:
        raise SystemExit("At least three candidates are required")
    if len(args.weights) != len(args.candidate_set):
        raise SystemExit("Weights must match candidate count")

    packet = Path(args.packet).resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    calls = []
    exact_confidence_alignments: dict[str, int] = {
        name: 0 for name, _directory in args.candidate_set
    }
    for call in tasks.get("calls", []):
        call_id = str(call["call_id"])
        gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        texts = []
        confidences = []
        for name, directory in args.candidate_set:
            result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            texts.append(result_text(result))
            token_values, exact = _token_confidences(result)
            confidences.append(token_values)
            exact_confidence_alignments[name] += int(exact)
        calls.append(
            {
                "call_id": call_id,
                "group": str(
                    call.get("clip_provenance", {}).get("original_source_id")
                    or call["source_id"]
                ),
                "reference": gold_tokens(gold),
                "texts": texts,
                "confidences": confidences,
            }
        )

    configurations = [
        Configuration(*values)
        for values in itertools.product(
            args.default_confidence,
            args.confidence_floor,
            args.confidence_exponent,
            args.null_confidence,
        )
    ]
    errors: dict[Configuration, dict[str, int]] = {}
    for config in configurations:
        by_call = {}
        for call in calls:
            fused = fuse_confidence_weighted(
                call["texts"],
                call["confidences"],
                weights=args.weights,
                default_confidence=config.default_confidence,
                confidence_floor=config.confidence_floor,
                confidence_exponent=config.confidence_exponent,
                null_confidence=config.null_confidence,
            )
            hypothesis = evaluation_words(" ".join(token.text for token in fused))
            edits = edit_counts(call["reference"], hypothesis)
            by_call[call["call_id"]] = (
                edits.substitutions + edits.deletions + edits.insertions
            )
        errors[config] = by_call

    baseline_by_call = {}
    for call in calls:
        fused = fuse(call["texts"], weights=args.weights)
        hypothesis = evaluation_words(" ".join(token.text for token in fused))
        edits = edit_counts(call["reference"], hypothesis)
        baseline_by_call[call["call_id"]] = (
            edits.substitutions + edits.deletions + edits.insertions
        )

    best_global = min(
        configurations,
        key=lambda config: (sum(errors[config].values()), _configuration_key(config)),
    )
    groups = sorted({call["group"] for call in calls})
    held_out_errors = 0
    folds = []
    for group in groups:
        train_ids = {call["call_id"] for call in calls if call["group"] != group}
        test_calls = [call for call in calls if call["group"] == group]
        selected = min(
            configurations,
            key=lambda config: (
                sum(errors[config][call_id] for call_id in train_ids),
                _configuration_key(config),
            ),
        )
        fold_errors = sum(errors[selected][call["call_id"]] for call in test_calls)
        held_out_errors += fold_errors
        folds.append(
            {
                "group": group,
                "call_ids": [call["call_id"] for call in test_calls],
                "selected": _configuration_key(selected),
                "errors": fold_errors,
            }
        )

    reference_words = sum(len(call["reference"]) for call in calls)
    global_errors = sum(errors[best_global].values())
    baseline_errors = sum(baseline_by_call.values())
    print(
        json.dumps(
            {
                "configuration_count": len(configurations),
                "weights": args.weights,
                "exact_confidence_alignments": exact_confidence_alignments,
                "baseline": {
                    "errors": baseline_errors,
                    "micro_word_accuracy": round(1 - baseline_errors / reference_words, 4),
                },
                "best_global": {
                    "configuration": _configuration_key(best_global),
                    "errors": global_errors,
                    "micro_word_accuracy": round(1 - global_errors / reference_words, 4),
                },
                "leave_one_original_call_out": {
                    "group_count": len(groups),
                    "errors": held_out_errors,
                    "reference_words": reference_words,
                    "micro_word_accuracy": round(
                        1 - held_out_errors / reference_words, 4
                    ),
                    "folds": folds,
                },
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
