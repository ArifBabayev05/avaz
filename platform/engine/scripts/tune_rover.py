from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words, gold_tokens
from azcall.rover import fuse, fuse_hierarchical
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


@dataclass(frozen=True)
class Configuration:
    indexes: tuple[int, ...]
    primary_index: int
    weights: tuple[float, ...]


def _configuration_key(config: Configuration, names: list[str]) -> str:
    selected = ",".join(names[index] for index in config.indexes)
    weights = ",".join(f"{weight:g}" for weight in config.weights)
    return f"models={selected};primary={config.primary_index};weights={weights}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate ROVER candidate weights")
    parser.add_argument("packet")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument("--candidate-set", action="append", type=_named_directory, required=True)
    parser.add_argument("--weight-values", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument(
        "--strategy",
        choices=("anchored", "hierarchical"),
        default="anchored",
    )
    args = parser.parse_args()
    if len(args.candidate_set) < 3:
        raise SystemExit("At least three candidates are required")

    packet = Path(args.packet).resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    names = [name for name, _directory in args.candidate_set]
    calls = []
    for call in tasks.get("calls", []):
        call_id = str(call["call_id"])
        gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        calls.append(
            {
                "call_id": call_id,
                "group": str(call.get("clip_provenance", {}).get("original_source_id") or call["source_id"]),
                "reference": gold_tokens(gold),
                "texts": [
                    result_text(json.loads((directory / f"{call_id}.json").read_text(encoding="utf-8")))
                    for _name, directory in args.candidate_set
                ],
            }
        )

    configurations = []
    all_indexes = tuple(range(len(names)))
    subsets = [all_indexes]
    if len(names) > 3:
        for subset_size in range(3, len(names)):
            subsets.extend(itertools.combinations(all_indexes, subset_size))
    seen = set()
    for indexes in subsets:
        for primary_index in range(len(indexes)):
            for raw_weights in itertools.product(args.weight_values, repeat=len(indexes)):
                scale = raw_weights[0]
                normalized = tuple(round(weight / scale, 6) for weight in raw_weights)
                key = (indexes, primary_index, normalized)
                if key in seen:
                    continue
                seen.add(key)
                configurations.append(Configuration(indexes, primary_index, normalized))

    errors: dict[Configuration, dict[str, int]] = {}
    for config in configurations:
        by_call = {}
        for call in calls:
            selected_texts = [call["texts"][index] for index in config.indexes]
            fuse_strategy = fuse_hierarchical if args.strategy == "hierarchical" else fuse
            fused = fuse_strategy(
                selected_texts,
                weights=config.weights,
                primary_index=config.primary_index,
            )
            hypothesis = evaluation_words(" ".join(token.text for token in fused))
            edits = edit_counts(call["reference"], hypothesis)
            by_call[call["call_id"]] = edits.substitutions + edits.deletions + edits.insertions
        errors[config] = by_call

    best_global = min(
        configurations,
        key=lambda config: (sum(errors[config].values()), _configuration_key(config, names)),
    )
    groups = sorted({call["group"] for call in calls})
    held_out_errors = 0
    held_out_words = 0
    folds = []
    for group in groups:
        train_ids = {call["call_id"] for call in calls if call["group"] != group}
        test_calls = [call for call in calls if call["group"] == group]
        selected = min(
            configurations,
            key=lambda config: (
                sum(errors[config][call_id] for call_id in train_ids),
                _configuration_key(config, names),
            ),
        )
        fold_errors = sum(errors[selected][call["call_id"]] for call in test_calls)
        fold_words = sum(len(call["reference"]) for call in test_calls)
        held_out_errors += fold_errors
        held_out_words += fold_words
        folds.append(
            {
                "group": group,
                "call_ids": [call["call_id"] for call in test_calls],
                "selected": _configuration_key(selected, names),
                "errors": fold_errors,
                "reference_words": fold_words,
            }
        )

    global_errors = sum(errors[best_global].values())
    reference_words = sum(len(call["reference"]) for call in calls)
    print(
        json.dumps(
            {
                "strategy": args.strategy,
                "configuration_count": len(configurations),
                "best_global": {
                    "configuration": _configuration_key(best_global, names),
                    "errors": global_errors,
                    "micro_word_accuracy": round(1 - global_errors / reference_words, 4),
                },
                "leave_one_original_call_out": {
                    "group_count": len(groups),
                    "errors": held_out_errors,
                    "reference_words": held_out_words,
                    "micro_word_accuracy": round(1 - held_out_errors / held_out_words, 4),
                    "folds": folds,
                },
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
