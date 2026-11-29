from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .evaluation import evaluate_prediction
from .gold_quality import audit_saved_gold
from .owner_gold import normalize_owner_gold


def _error_total(value: dict) -> int:
    return sum(int(value.get(key, 0)) for key in ("substitutions", "deletions", "insertions"))


def _summarize(rows: list[dict]) -> dict:
    word_errors = sum(row["word_errors"] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    speaker_errors = sum(row["speaker_errors"] for row in rows)
    speaker_reference_words = sum(row["speaker_reference_words"] for row in rows)
    numeric_errors = sum(row["numeric_errors"] for row in rows)
    reference_numeric_entities = sum(row["reference_numeric_entities"] for row in rows)

    def accuracy(errors: int, reference: int) -> float | None:
        return round(1 - errors / reference, 4) if reference else None

    return {
        "word_errors": word_errors,
        "reference_words": reference_words,
        "text_accuracy": accuracy(word_errors, reference_words),
        "speaker_attributed_word_errors": speaker_errors,
        "speaker_attributed_reference_words": speaker_reference_words,
        "speaker_attributed_accuracy": accuracy(
            speaker_errors, speaker_reference_words
        ),
        "numeric_entity_errors": numeric_errors,
        "reference_numeric_entities": reference_numeric_entities,
        "numeric_entity_accuracy": accuracy(
            numeric_errors, reference_numeric_entities
        ),
    }


def evaluate_progressive_gold(
    *,
    packet: Path,
    candidate_dirs: Mapping[str, Path],
    annotator: str = "owner",
    blind_only: bool = True,
) -> dict:
    """Score only quality-ready saved drafts, explicitly as provisional evidence.

    All candidates are compared on the same intersection of available calls.
    This prevents a partly generated provider from receiving an easier subset.
    """
    packet = packet.resolve()
    if not candidate_dirs:
        raise ValueError("At least one candidate directory is required")
    labels = list(candidate_dirs)
    if len(set(labels)) != len(labels) or any(not str(label).strip() for label in labels):
        raise ValueError("Candidate labels must be unique and non-empty")

    quality = audit_saved_gold(packet, annotator=annotator)
    readiness_key = (
        "ready_for_blind_evaluation_review_call_ids"
        if blind_only
        else "ready_for_training_review_call_ids"
    )
    eligible = list(quality[readiness_key])
    if not eligible:
        raise ValueError("No quality-ready saved Gold calls are available")

    resolved_dirs = {
        str(label): Path(path).resolve() for label, path in candidate_dirs.items()
    }
    missing_by_candidate = {
        label: [
            call_id
            for call_id in eligible
            if not (directory / f"{call_id}.json").is_file()
        ]
        for label, directory in resolved_dirs.items()
    }
    common_call_ids = [
        call_id
        for call_id in eligible
        if all(call_id not in missing for missing in missing_by_candidate.values())
    ]
    if not common_call_ids:
        raise ValueError("Candidates have no common quality-ready Gold calls")

    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    tasks = {str(call["call_id"]): call for call in manifest["calls"]}
    model_rows: dict[str, list[dict]] = {label: [] for label in labels}
    normalization_audits: dict[str, dict] = {}
    for call_id in common_call_ids:
        task = tasks[call_id]
        source_id = str(task["source_id"])
        gold_path = packet / "gold" / "drafts" / annotator / f"{call_id}.json"
        raw_gold = json.loads(gold_path.read_text(encoding="utf-8"))
        if str(raw_gold.get("source_id") or "") != source_id:
            raise ValueError(f"Gold source_id mismatch: {call_id}")
        gold, normalization_audit = normalize_owner_gold(
            raw_gold,
            allow_revealed_for_training=not blind_only,
        )
        normalization_audits[call_id] = normalization_audit
        for label, directory in resolved_dirs.items():
            prediction_path = directory / f"{call_id}.json"
            prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
            if str(prediction.get("source_id") or "") != source_id:
                raise ValueError(
                    f"Prediction source_id mismatch for {label}: {call_id}"
                )
            evaluation = evaluate_prediction(prediction, gold)
            word = evaluation["word_errors"]
            speaker = evaluation["speaker_attributed_word_errors"]
            numeric = evaluation["numeric_entity_errors"]
            model_rows[label].append(
                {
                    "call_id": call_id,
                    "source_id": source_id,
                    "source_group": str(
                        (task.get("clip_provenance") or {}).get(
                            "original_source_id", ""
                        )
                    ),
                    "word_errors": _error_total(word),
                    "reference_words": int(word["reference_words"]),
                    "speaker_errors": _error_total(speaker),
                    "speaker_reference_words": int(speaker["reference_words"]),
                    "numeric_errors": _error_total(numeric),
                    "reference_numeric_entities": int(
                        numeric["reference_entities"]
                    ),
                }
            )

    limitations = [
        "Gold is a single-owner draft and has not been independently adjudicated"
    ]
    if quality["missing_call_ids"]:
        limitations.append("The packet is still incomplete")
    if quality["needs_human_quality_review_call_ids"]:
        limitations.append("Calls with annotation quality warnings were excluded")
    limitations.append(
        "Results are progressive evidence, not a production promotion decision"
    )

    return {
        "schema_version": 1,
        "method": "progressive_quality_ready_owner_gold_v2",
        "packet": str(packet),
        "annotator": annotator,
        "single_owner_provisional": True,
        "blind_only": blind_only,
        "saved_call_count": quality["saved_call_count"],
        "eligible_call_ids": eligible,
        "common_evaluated_call_ids": common_call_ids,
        "excluded_quality_warning_call_ids": quality[
            "needs_human_quality_review_call_ids"
        ],
        "missing_by_candidate": missing_by_candidate,
        "candidate_set_complete": all(
            not missing for missing in missing_by_candidate.values()
        ),
        "source_group_count": len(
            {
                row["source_group"]
                for rows in model_rows.values()
                for row in rows
                if row["source_group"]
            }
        ),
        "owner_gold_normalization": {
            "applied": True,
            "duplicate_segments_removed": sum(
                int(audit.get("duplicate_segments_removed", 0))
                for audit in normalization_audits.values()
            ),
            "cross_role_duplicate_words_removed": sum(
                int(audit.get("cross_role_duplicate_words_removed", 0))
                for audit in normalization_audits.values()
            ),
            "calls": normalization_audits,
            "source_files_modified": False,
        },
        "models": {
            label: {
                "candidate_dir": str(resolved_dirs[label]),
                "rows": rows,
                "totals": _summarize(rows),
            }
            for label, rows in model_rows.items()
        },
        "promotion_allowed": False,
        "limitations": limitations,
    }
