from __future__ import annotations

"""Source-group cross-validate guarded numeric anchoring against owner Gold."""

import argparse
import json
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words, numeric_entities
from azcall.rover import anchor_numeric_tokens
from azcall.transcript_adjudicator import result_text


STRATEGIES = ("anchor", "coverage_guard", "always_anchor_numbers")


def _read(path: Path, source_id: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("source_id") != source_id:
        raise ValueError(f"Prediction source_id mismatch: {path}")
    if not result_text(payload).strip():
        raise ValueError(f"Prediction transcript is empty: {path}")
    return payload


def _errors(reference: list[str], hypothesis: str) -> tuple[int, int]:
    hypothesis_tokens = evaluation_words(hypothesis)
    words = edit_counts(reference, hypothesis_tokens)
    numbers = edit_counts(
        numeric_entities(reference), numeric_entities(hypothesis_tokens)
    )
    return (
        words.substitutions + words.deletions + words.insertions,
        numbers.substitutions + numbers.deletions + numbers.insertions,
    )


def _summary(rows: list[dict], strategy: str) -> dict:
    word_errors = sum(row["errors"][strategy][0] for row in rows)
    numeric_errors = sum(row["errors"][strategy][1] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    reference_entities = sum(row["reference_entities"] for row in rows)
    return {
        "word_errors": word_errors,
        "reference_words": reference_words,
        "micro_word_accuracy": round(1 - word_errors / reference_words, 4),
        "numeric_entity_errors": numeric_errors,
        "reference_numeric_entities": reference_entities,
        "micro_numeric_accuracy": round(
            1 - numeric_errors / max(reference_entities, 1), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--numeric-dir", type=Path, required=True)
    parser.add_argument("--reviewer", default="reviewer-a")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    anchor_dir = args.anchor_dir.resolve()
    numeric_dir = args.numeric_dir.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        source_group = str(
            call.get("clip_provenance", {}).get("original_source_id", "")
        )
        if not source_group:
            raise ValueError(f"Missing original source group: {call_id}")
        gold = json.loads(
            (
                packet
                / "gold"
                / "owner-reviewed"
                / args.reviewer
                / f"{call_id}.json"
            ).read_text(encoding="utf-8")
        )
        if gold.get("source_id") != source_id:
            raise ValueError(f"Gold source_id mismatch: {call_id}")
        reference = evaluation_words(
            " ".join(str(segment["text"]) for segment in gold["segments"])
        )
        anchor = result_text(_read(anchor_dir / f"{call_id}.json", source_id))
        numeric = result_text(_read(numeric_dir / f"{call_id}.json", source_id))
        hypotheses = {
            "anchor": anchor,
            "coverage_guard": " ".join(
                token.text for token in anchor_numeric_tokens(anchor, numeric)
            ),
            "always_anchor_numbers": " ".join(
                token.text
                for token in anchor_numeric_tokens(
                    anchor,
                    numeric,
                    require_non_decreasing_numeric_coverage=False,
                )
            ),
        }
        rows.append(
            {
                "call_id": call_id,
                "source_group": source_group,
                "reference_words": len(reference),
                "reference_entities": len(numeric_entities(reference)),
                "errors": {
                    strategy: _errors(reference, hypothesis)
                    for strategy, hypothesis in hypotheses.items()
                },
            }
        )

    groups = sorted({row["source_group"] for row in rows})
    if len(groups) < 2:
        raise ValueError("Source-group cross-validation requires at least two groups")
    held_out_rows = []
    folds = []
    for group in groups:
        training = [row for row in rows if row["source_group"] != group]
        held_out = [row for row in rows if row["source_group"] == group]
        selected = min(
            STRATEGIES,
            key=lambda strategy: (
                sum(row["errors"][strategy][1] for row in training),
                sum(row["errors"][strategy][0] for row in training),
                STRATEGIES.index(strategy),
            ),
        )
        folds.append(
            {
                "held_out_source_group": group,
                "held_out_call_ids": [row["call_id"] for row in held_out],
                "selected_strategy": selected,
                "training_numeric_errors": sum(
                    row["errors"][selected][1] for row in training
                ),
                "training_word_errors": sum(
                    row["errors"][selected][0] for row in training
                ),
            }
        )
        held_out_rows.extend(
            {**row, "cross_validated": row["errors"][selected]}
            for row in held_out
        )

    cross_validated_word_errors = sum(row["cross_validated"][0] for row in held_out_rows)
    cross_validated_numeric_errors = sum(
        row["cross_validated"][1] for row in held_out_rows
    )
    reference_words = sum(row["reference_words"] for row in rows)
    reference_entities = sum(row["reference_entities"] for row in rows)
    result = {
        "schema_version": 1,
        "method": "leave_one_original_source_group_out_numeric_anchor_selection_v1",
        "reviewer": args.reviewer,
        "clip_count": len(rows),
        "source_group_count": len(groups),
        "strategy_order_for_ties": list(STRATEGIES),
        "selection_objective": "minimum numeric errors, then word errors, then conservative strategy order",
        "direct_diagnostic_only": {
            strategy: _summary(rows, strategy) for strategy in STRATEGIES
        },
        "cross_validated": {
            "word_errors": cross_validated_word_errors,
            "reference_words": reference_words,
            "micro_word_accuracy": round(
                1 - cross_validated_word_errors / reference_words, 4
            ),
            "numeric_entity_errors": cross_validated_numeric_errors,
            "reference_numeric_entities": reference_entities,
            "micro_numeric_accuracy": round(
                1 - cross_validated_numeric_errors / max(reference_entities, 1), 4
            ),
        },
        "folds": folds,
        "held_out_results": [
            {
                "call_id": row["call_id"],
                "source_group": row["source_group"],
                "anchor_word_errors": row["errors"]["anchor"][0],
                "anchor_numeric_errors": row["errors"]["anchor"][1],
                "cross_validated_word_errors": row["cross_validated"][0],
                "cross_validated_numeric_errors": row["cross_validated"][1],
            }
            for row in sorted(held_out_rows, key=lambda item: item["call_id"])
        ],
        "promotion_allowed": False,
        "limitations": [
            "Owner-reviewed Gold is a single-annotator draft",
            "The packet is targeted toward difficult disagreement clips",
            "Independent representative Gold confirmation is required before production enablement",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps(result["cross_validated"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
