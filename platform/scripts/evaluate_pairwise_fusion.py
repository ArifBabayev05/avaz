#!/usr/bin/env python
"""Cross-validate confidence-weighted fusion for two STT providers.

This is an experiment gate, not a production selector. It uses deterministic
folds so a configuration is always chosen without seeing the held-out clips.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.evaluation import edit_counts  # noqa: E402
from azcall.quality import normalized_words  # noqa: E402
from azcall.rover import (  # noqa: E402
    align_token_confidences,
    fuse_confidence_weighted,
)
from azcall.transcript_adjudicator import result_text  # noqa: E402


@dataclass(frozen=True, slots=True)
class FusionConfig:
    primary_index: int
    first_weight: float
    second_weight: float
    confidence_floor: float
    confidence_exponent: float
    null_confidence: float


def _word_confidences(result: dict) -> list[tuple[str, float | None]]:
    return [
        (str(word.get("text", "")), word.get("probability"))
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if str(word.get("text", "")).strip()
    ]


def _fused_text(first: dict, second: dict, config: FusionConfig) -> str:
    texts = [result_text(first), result_text(second)]
    confidence_rows = [
        align_token_confidences(text, _word_confidences(result))[0]
        for text, result in zip(texts, (first, second))
    ]
    tokens = fuse_confidence_weighted(
        texts,
        confidence_rows,
        weights=(config.first_weight, config.second_weight),
        primary_index=config.primary_index,
        default_confidence=0.75,
        confidence_floor=config.confidence_floor,
        confidence_exponent=config.confidence_exponent,
        null_confidence=config.null_confidence,
    )
    return " ".join(token.text for token in tokens)


def _errors(reference: str, hypothesis: str) -> tuple[int, int]:
    edits = edit_counts(normalized_words(reference), normalized_words(hypothesis))
    return (
        edits.substitutions + edits.deletions + edits.insertions,
        edits.reference_length,
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _summarize(rows: list[dict], key: str) -> dict:
    errors = sum(row[key][0] for row in rows)
    words = sum(row[key][1] for row in rows)
    rates = [row[key][0] / max(row[key][1], 1) for row in rows]
    return {
        "word_errors": errors,
        "reference_words": words,
        "micro_wer": round(errors / max(words, 1), 4),
        "word_accuracy": round(1 - errors / max(words, 1), 4),
        "mean_clip_wer": round(sum(rates) / max(len(rates), 1), 4),
        "p90_clip_wer": round(_percentile(rates, 0.9), 4),
        "exact_match_count": sum(row[key][0] == 0 for row in rows),
    }


def configurations() -> list[FusionConfig]:
    return [
        FusionConfig(*values)
        for values in product(
            (0, 1),
            (0.7, 0.85, 1.0, 1.15, 1.3),
            (1.0,),
            (0.2, 0.3, 0.4),
            (1.0, 1.5, 2.0),
            (0.5, 0.75, 1.0),
        )
    ]


def evaluate(
    *, packet: Path, first_dir: Path, second_dir: Path, folds: int = 6
) -> dict:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    configs = configurations()
    rows: list[dict] = []
    for index, call in enumerate(manifest["calls"]):
        call_id = str(call["call_id"])
        gold = json.loads((packet / call["gold_file"]).read_text(encoding="utf-8"))
        reference = " ".join(segment["text"] for segment in gold["segments"])
        first = json.loads((first_dir / f"{call_id}.json").read_text(encoding="utf-8"))
        second = json.loads((second_dir / f"{call_id}.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "call_id": call_id,
                "fold": index % folds,
                "first": _errors(reference, result_text(first)),
                "second": _errors(reference, result_text(second)),
                "fusion": {
                    config: _errors(reference, _fused_text(first, second, config))
                    for config in configs
                },
            }
        )

    selected_rows: list[dict] = []
    fold_configs: list[dict] = []
    for fold in range(folds):
        training = [row for row in rows if row["fold"] != fold]
        held_out = [row for row in rows if row["fold"] == fold]
        ranked = sorted(
            configs,
            key=lambda config: (
                sum(row["fusion"][config][0] for row in training),
                abs(config.first_weight - config.second_weight),
                config.primary_index,
                repr(config),
            ),
        )
        selected = ranked[0]
        fold_configs.append(
            {
                "fold": fold,
                "config": asdict(selected),
                "training_word_errors": sum(
                    row["fusion"][selected][0] for row in training
                ),
            }
        )
        for row in held_out:
            selected_rows.append({**row, "cross_validated": row["fusion"][selected]})

    global_best = min(
        configs,
        key=lambda config: (
            sum(row["fusion"][config][0] for row in rows),
            abs(config.first_weight - config.second_weight),
            config.primary_index,
            repr(config),
        ),
    )
    comparison = {
        "first": _summarize(rows, "first"),
        "second": _summarize(rows, "second"),
        "cross_validated_fusion": _summarize(selected_rows, "cross_validated"),
    }
    wins = sum(row["cross_validated"][0] < row["second"][0] for row in selected_rows)
    losses = sum(row["cross_validated"][0] > row["second"][0] for row in selected_rows)
    return {
        "schema_version": 1,
        "method": "deterministic_k_fold_pairwise_confidence_fusion",
        "folds": folds,
        "clip_count": len(rows),
        "comparison": comparison,
        "cross_validated_vs_second": {
            "clip_wins": wins,
            "clip_ties": len(rows) - wins - losses,
            "clip_losses": losses,
        },
        "fold_configs": fold_configs,
        "global_best_diagnostic_only": {
            "config": asdict(global_best),
            "word_errors": sum(row["fusion"][global_best][0] for row in rows),
        },
        "promotion_allowed": False,
        "limitations": [
            "Read-speech text benchmark only",
            "No call-center roles or overlap in this packet",
            "Global best is in-sample and diagnostic only",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        packet=args.packet.resolve(),
        first_dir=args.first.resolve(),
        second_dir=args.second.resolve(),
        folds=args.folds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
