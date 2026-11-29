from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from .evaluation import edit_counts, evaluation_words
from .rover import align_token_confidences, fuse, fuse_confidence_weighted
from .transcript_adjudicator import result_text


@dataclass(frozen=True, slots=True)
class FusionConfig:
    method: str
    primary_index: int
    first_weight: float
    second_weight: float
    confidence_floor: float = 0.0
    confidence_exponent: float = 1.0
    null_confidence: float = 1.0


def configurations() -> list[FusionConfig]:
    """Return a deliberately small, predeclared pairwise search space."""
    plain = [
        FusionConfig("plain_rover", primary, first, 1.0)
        for primary, first in product((0, 1), (0.85, 1.0, 1.15))
    ]
    confidence = [
        FusionConfig("confidence_rover", *values)
        for values in product(
            (0, 1),
            (0.7, 0.85, 1.0, 1.15, 1.3),
            (1.0,),
            (0.2, 0.3, 0.4),
            (1.0, 1.5, 2.0),
            (0.5, 0.75, 1.0),
        )
    ]
    return plain + confidence


def _word_confidences(result: dict) -> list[tuple[str, float | None]]:
    return [
        (str(word.get("text", "")), word.get("probability"))
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if str(word.get("text", "")).strip()
    ]


def _candidate_text(result: dict) -> str:
    """Use the same segment/word stream that the production evaluator scores."""
    pieces: list[str] = []
    for segment in result.get("transcript", {}).get("segments", []):
        words = [
            str(word.get("text", "")).strip()
            for word in segment.get("words", [])
            if str(word.get("text", "")).strip()
        ]
        if words:
            pieces.extend(words)
        elif str(segment.get("text", "")).strip():
            pieces.append(str(segment["text"]).strip())
    return " ".join(pieces) or result_text(result)


def fused_text(first: dict, second: dict, config: FusionConfig) -> str:
    texts = [_candidate_text(first), _candidate_text(second)]
    # ROVER tokenization deliberately strips punctuation.  Passing the exact
    # same provider result through it can therefore turn a clock such as
    # ``10:00`` into ``10 00`` and make a fail-closed fallback score worse than
    # its anchor.  Identical candidates contain no evidence to fuse, so retain
    # the original evaluated stream byte-for-byte.
    if texts[0] == texts[1]:
        return texts[0]
    weights = (config.first_weight, config.second_weight)
    if config.method == "plain_rover":
        tokens = fuse(texts, weights=weights, primary_index=config.primary_index)
    elif config.method == "confidence_rover":
        confidence_rows = [
            align_token_confidences(text, _word_confidences(result))[0]
            for text, result in zip(texts, (first, second))
        ]
        tokens = fuse_confidence_weighted(
            texts,
            confidence_rows,
            weights=weights,
            primary_index=config.primary_index,
            default_confidence=0.75,
            confidence_floor=config.confidence_floor,
            confidence_exponent=config.confidence_exponent,
            null_confidence=config.null_confidence,
        )
    else:
        raise ValueError(f"Unsupported fusion method: {config.method}")
    return " ".join(token.text for token in tokens)


def _errors(reference: str, hypothesis: str) -> tuple[int, int]:
    edits = edit_counts(evaluation_words(reference), evaluation_words(hypothesis))
    return (
        edits.substitutions + edits.deletions + edits.insertions,
        edits.reference_length,
    )


def _distance(left: str, right: str) -> int:
    return _errors(left, right)[0]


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


def _read_result(path: Path, expected_source_id: str) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("source_id") != expected_source_id:
        raise ValueError(f"Candidate source_id mismatch: {path}")
    if not _candidate_text(result):
        raise ValueError(f"Candidate transcript is empty: {path}")
    return result


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_identity(entries: list[tuple[str, dict]]) -> dict:
    rows = [
        {
            "call_id": call_id,
            "source_id": str(result.get("source_id") or ""),
            "result_sha256": _canonical_sha256(result),
        }
        for call_id, result in sorted(entries, key=lambda item: item[0])
    ]
    configuration_values = [
        str(result.get("configuration_digest") or "").strip()
        for _, result in entries
    ]
    configuration_digests = sorted(
        {value for value in configuration_values if value}
    )
    configuration_digest_count = sum(bool(value) for value in configuration_values)
    return {
        "result_count": len(rows),
        "result_set_sha256": _canonical_sha256(rows),
        "configuration_digests": configuration_digests,
        "configuration_digest_count": configuration_digest_count,
        "configuration_digest_coverage": round(
            configuration_digest_count / max(len(rows), 1), 4
        ),
        "configuration_coherent": (
            not configuration_digests
            or (
                len(configuration_digests) == 1
                and configuration_digest_count == len(rows)
            )
        ),
        "providers": sorted(
            {
                str(result.get("provider"))
                for _, result in entries
                if str(result.get("provider") or "").strip()
            }
        ),
        "models": sorted(
            {
                str(result.get("model"))
                for _, result in entries
                if str(result.get("model") or "").strip()
            }
        ),
    }


def evaluate_owner_gold_pairwise(
    *,
    packet: Path,
    first_dir: Path,
    second_dir: Path,
    reviewer: str = "reviewer-a",
    selected_call_ids: set[str] | None = None,
    second_fallback_to_first: bool = False,
) -> dict:
    """Evaluate pairwise fusion with one original audio source held out per fold."""
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    manifest_calls = manifest["calls"]
    known_call_ids = {str(call["call_id"]) for call in manifest_calls}
    requested_call_ids = set(selected_call_ids or ())
    unknown_call_ids = sorted(requested_call_ids - known_call_ids)
    if unknown_call_ids:
        raise ValueError(f"Unknown selected calls: {unknown_call_ids}")
    calls = (
        [
            call
            for call in manifest_calls
            if str(call["call_id"]) in requested_call_ids
        ]
        if requested_call_ids
        else manifest_calls
    )
    if not calls:
        raise ValueError("No calls selected for pairwise evaluation")
    configs = configurations()
    rows: list[dict] = []
    first_identity_entries: list[tuple[str, dict]] = []
    second_identity_entries: list[tuple[str, dict]] = []
    second_fallback_call_ids: list[str] = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        group = str(call.get("clip_provenance", {}).get("original_source_id", ""))
        if not group:
            raise ValueError(f"Missing original_source_id for {call_id}")
        gold_path = packet / "gold" / "owner-reviewed" / reviewer / f"{call_id}.json"
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        if gold.get("source_id") != source_id:
            raise ValueError(f"Gold source_id mismatch for {call_id}")
        reference = " ".join(str(segment["text"]) for segment in gold["segments"])
        first = _read_result(first_dir / f"{call_id}.json", source_id)
        second_path = second_dir / f"{call_id}.json"
        if not second_path.is_file() and second_fallback_to_first:
            second = first
            second_fallback_call_ids.append(call_id)
        else:
            second = _read_result(second_path, source_id)
        first_identity_entries.append((call_id, first))
        second_identity_entries.append((call_id, second))
        first_text = _candidate_text(first)
        second_text = _candidate_text(second)
        fusion_texts = {config: fused_text(first, second, config) for config in configs}
        rows.append(
            {
                "call_id": call_id,
                "source_group": group,
                "first": _errors(reference, first_text),
                "second": _errors(reference, second_text),
                "fusion": {
                    config: _errors(reference, text)
                    for config, text in fusion_texts.items()
                },
                "fusion_distance_from_first": {
                    config: _distance(first_text, text)
                    for config, text in fusion_texts.items()
                },
            }
        )

    groups = sorted({row["source_group"] for row in rows})
    if len(groups) < 2:
        raise ValueError("Source-group cross-validation requires at least two groups")

    selected_rows: list[dict] = []
    folds: list[dict] = []
    for group in groups:
        training = [row for row in rows if row["source_group"] != group]
        held_out = [row for row in rows if row["source_group"] == group]
        ranked = sorted(
            configs,
            key=lambda config: (
                sum(row["fusion"][config][0] for row in training),
                sum(
                    row["fusion"][config][0] > row["first"][0]
                    for row in training
                ),
                sum(row["fusion_distance_from_first"][config] for row in training),
                int(config.primary_index != 0),
                abs(config.first_weight - config.second_weight),
                repr(config),
            ),
        )
        selected = ranked[0]
        folds.append(
            {
                "held_out_source_group": group,
                "held_out_calls": [row["call_id"] for row in held_out],
                "config": asdict(selected),
                "training_word_errors": sum(
                    row["fusion"][selected][0] for row in training
                ),
            }
        )
        for row in held_out:
            selected_rows.append(
                {
                    **row,
                    "cross_validated": row["fusion"][selected],
                    "selected_config": selected,
                }
            )

    global_best = min(
        configs,
        key=lambda config: (
            sum(row["fusion"][config][0] for row in rows),
            sum(row["fusion_distance_from_first"][config] for row in rows),
            repr(config),
        ),
    )
    wins = sum(row["cross_validated"][0] < row["first"][0] for row in selected_rows)
    losses = sum(row["cross_validated"][0] > row["first"][0] for row in selected_rows)
    evaluated_call_ids = {row["call_id"] for row in rows}
    missing_call_ids = sorted(known_call_ids - evaluated_call_ids)
    return {
        "schema_version": 1,
        "method": "leave_one_original_source_group_out_pairwise_fusion",
        "reviewer": reviewer,
        "expected_clip_count": len(manifest_calls),
        "clip_count": len(rows),
        "operationally_complete": not missing_call_ids,
        "missing_call_ids": missing_call_ids,
        "second_provider_complete": not second_fallback_call_ids,
        "second_fallback_to_first": second_fallback_to_first,
        "second_fallback_call_ids": sorted(second_fallback_call_ids),
        "source_group_count": len(groups),
        "candidate_identity": {
            "first": _candidate_identity(first_identity_entries),
            "second": _candidate_identity(second_identity_entries),
        },
        "comparison": {
            "first": _summarize(rows, "first"),
            "second": _summarize(rows, "second"),
            "cross_validated_fusion": _summarize(
                selected_rows, "cross_validated"
            ),
        },
        "cross_validated_vs_first": {
            "clip_wins": wins,
            "clip_ties": len(rows) - wins - losses,
            "clip_losses": losses,
        },
        "folds": folds,
        "held_out_results": [
            {
                "call_id": row["call_id"],
                "source_group": row["source_group"],
                "first_word_errors": row["first"][0],
                "second_word_errors": row["second"][0],
                "fusion_word_errors": row["cross_validated"][0],
            }
            for row in sorted(selected_rows, key=lambda item: item["call_id"])
        ],
        "global_best_diagnostic_only": {
            "config": asdict(global_best),
            "word_errors": sum(row["fusion"][global_best][0] for row in rows),
        },
        "promotion_allowed": False,
        "limitations": [
            "Owner-reviewed Gold is a single-annotator draft, not adjudicated production Gold",
            "The packet is targeted toward difficult disagreement clips",
            "Each configuration is selected without its held-out original audio source",
            "The global best is in-sample and diagnostic only",
            *(
                [
                    "Candidate set is operationally incomplete; subset metrics cannot satisfy the production gate"
                ]
                if missing_call_ids
                else []
            ),
            *(
                [
                    "Second provider failed on at least one call; the measured complete route used the first candidate as a fail-closed fallback"
                ]
                if second_fallback_call_ids
                else []
            ),
        ],
    }
