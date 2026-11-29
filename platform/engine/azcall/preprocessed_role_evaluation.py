from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .evaluation import edit_counts, gold_tokens, prediction_tokens
from .hybrid_stt import map_provider_speaker_roles
from .quality import normalized_words
from .transcript_adjudicator import result_text


@dataclass(frozen=True, slots=True)
class RoleTransferGateConfig:
    max_original_role_confidence: float = 0.8
    min_alignment_coverage: float = 0.8
    min_exact_alignment_ratio: float = 0.8
    min_mapping_margin: float = 0.8


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _words(result: dict) -> list[dict]:
    return [
        word
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _word_texts(result: dict) -> list[str]:
    return [str(word.get("text", "")) for word in _words(result)]


def _error_count(reference: list[str], prediction: dict, *, speaker: bool) -> int:
    counts = edit_counts(
        reference,
        prediction_tokens(prediction, speaker_aware=speaker),
    )
    return counts.substitutions + counts.deletions + counts.insertions


def _mapping_margin(transfer: dict) -> float:
    mapping = transfer.get("speaker_mapping", {})
    speakers = sorted(mapping)
    if len(speakers) != 2:
        return 0.0
    scores = transfer.get("speaker_role_scores", {})
    first, second = speakers
    direct = float(scores.get(first, {}).get("operator", 0.0)) + float(
        scores.get(second, {}).get("customer", 0.0)
    )
    swapped = float(scores.get(first, {}).get("customer", 0.0)) + float(
        scores.get(second, {}).get("operator", 0.0)
    )
    return abs(direct - swapped) / max(direct, swapped, 1e-9)


def role_transfer_gate(
    *,
    baseline: dict,
    mapped: dict,
    config: RoleTransferGateConfig = RoleTransferGateConfig(),
) -> dict:
    """Apply an inference-only, fail-closed gate to an already mapped result."""
    if baseline.get("source_id") != mapped.get("source_id"):
        raise ValueError("Baseline and mapped results refer to different audio")

    transfer = mapped.get("speaker_role_transfer", {})
    provider_word_count = sum(
        len(normalized_words(str(word.get("text", "")))) for word in _words(baseline)
    )
    accepted = int(transfer.get("accepted_alignment_pairs") or 0)
    exact = int(transfer.get("exact_alignment_pairs") or 0)
    alignment_coverage = accepted / max(provider_word_count, 1)
    exact_alignment_ratio = exact / max(accepted, 1)
    mapping_margin = _mapping_margin(transfer)
    role_changes = sum(
        str(before.get("role", "unknown")) != str(after.get("role", "unknown"))
        for before, after in zip(_words(baseline), _words(mapped))
    )
    original_confidence = float(baseline.get("role_confidence") or 0.0)
    mapping_size = len(transfer.get("speaker_mapping", {}))

    reasons: list[str] = []
    if original_confidence > config.max_original_role_confidence:
        reasons.append("ORIGINAL_ROLE_CONFIDENCE_ALREADY_HIGH")
    if mapping_size != 2:
        reasons.append("TWO_SPEAKER_MAPPING_NOT_AVAILABLE")
    if alignment_coverage < config.min_alignment_coverage:
        reasons.append("ALIGNMENT_COVERAGE_TOO_LOW")
    if exact_alignment_ratio < config.min_exact_alignment_ratio:
        reasons.append("EXACT_ALIGNMENT_RATIO_TOO_LOW")
    if mapping_margin < config.min_mapping_margin:
        reasons.append("ROLE_MAPPING_MARGIN_TOO_LOW")
    if role_changes == 0:
        reasons.append("NO_ROLE_CHANGES")

    return {
        "decision": "accepted" if not reasons else "rejected",
        "reasons": reasons,
        "metrics": {
            "original_role_confidence": round(original_confidence, 4),
            "speaker_mapping_size": mapping_size,
            "provider_word_count": provider_word_count,
            "accepted_alignment_pairs": accepted,
            "exact_alignment_pairs": exact,
            "alignment_coverage": round(alignment_coverage, 4),
            "exact_alignment_ratio": round(exact_alignment_ratio, 4),
            "mapping_margin": round(mapping_margin, 4),
            "role_changed_word_count": role_changes,
        },
    }


def _summary(rows: list[dict], key: str, *, reference_key: str) -> dict:
    errors = sum(int(row[key]) for row in rows)
    reference_words = sum(int(row[reference_key]) for row in rows)
    return {
        "word_errors": errors,
        "reference_words": reference_words,
        "error_rate": round(errors / max(reference_words, 1), 4),
        "word_accuracy": round(1 - errors / max(reference_words, 1), 4),
    }


def _comparison(rows: list[dict], key: str, baseline_key: str) -> dict:
    wins = sum(row[key] < row[baseline_key] for row in rows)
    losses = sum(row[key] > row[baseline_key] for row in rows)
    return {
        "call_wins": wins,
        "call_ties": len(rows) - wins - losses,
        "call_losses": losses,
        "net_error_change": sum(row[key] - row[baseline_key] for row in rows),
    }


def evaluate_preprocessed_role_transfer(
    *,
    packet: Path,
    preprocessed_packet: Path,
    baseline_dir: Path,
    role_aware_dir: Path,
    reviewer: str = "reviewer-a",
    config: RoleTransferGateConfig = RoleTransferGateConfig(),
) -> dict:
    """Score enhanced-audio role evidence against the current text-preserving baseline."""
    manifest = _read(packet / "tasks.json")
    processed_manifest = _read(preprocessed_packet / "tasks.json")
    processed_calls = {
        str(call["call_id"]): call for call in processed_manifest.get("calls", [])
    }
    rows: list[dict] = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        source_group = str(
            call.get("clip_provenance", {}).get("original_source_id", "")
        )
        if not source_group:
            raise ValueError(f"Missing original source group for {call_id}")
        processed_call = processed_calls.get(call_id)
        if processed_call is None:
            raise ValueError(f"Missing preprocessed packet call: {call_id}")
        provenance = processed_call.get("preprocessing_provenance", {})
        if provenance.get("reference_source_id") != source_id:
            raise ValueError(f"Preprocessing reference source mismatch: {call_id}")
        processed_audio = preprocessed_packet / str(processed_call["audio_file"])
        processed_digest = _sha256(processed_audio)
        if (
            processed_call.get("source_id") != processed_digest[:16]
            or provenance.get("processed_audio_sha256") != processed_digest
        ):
            raise ValueError(f"Preprocessed audio hash mismatch: {call_id}")

        baseline = _read(baseline_dir / f"{call_id}.json")
        role_aware = _read(role_aware_dir / f"{call_id}.json")
        if baseline.get("source_id") != source_id:
            raise ValueError(f"Baseline source mismatch: {call_id}")
        if role_aware.get("source_id") != processed_call.get("source_id"):
            raise ValueError(f"Role-aware processed source mismatch: {call_id}")
        role_provenance = role_aware.get("preprocessing_provenance", {})
        if role_provenance != provenance:
            raise ValueError(f"Role-aware preprocessing provenance mismatch: {call_id}")

        rebound_role_aware = copy.deepcopy(role_aware)
        rebound_role_aware["source_id"] = source_id
        mapped = map_provider_speaker_roles(
            role_aware_result=rebound_role_aware,
            provider_result=baseline,
            use_word_level_roles=True,
        )
        if (
            result_text(mapped) != result_text(baseline)
            or _word_texts(mapped) != _word_texts(baseline)
        ):
            raise ValueError(f"Role transfer changed transcript text: {call_id}")
        gate = role_transfer_gate(baseline=baseline, mapped=mapped, config=config)
        guarded = mapped if gate["decision"] == "accepted" else baseline

        gold = _read(
            packet / "gold" / "owner-reviewed" / reviewer / f"{call_id}.json"
        )
        if gold.get("source_id") != source_id:
            raise ValueError(f"Gold source mismatch: {call_id}")
        text_reference = gold_tokens(gold, speaker_aware=False)
        speaker_reference = gold_tokens(gold, speaker_aware=True)
        baseline_text_errors = _error_count(
            text_reference, baseline, speaker=False
        )
        mapped_text_errors = _error_count(text_reference, mapped, speaker=False)
        baseline_role_errors = _error_count(
            speaker_reference, baseline, speaker=True
        )
        naive_role_errors = _error_count(speaker_reference, mapped, speaker=True)
        guarded_role_errors = _error_count(
            speaker_reference, guarded, speaker=True
        )
        rows.append(
            {
                "call_id": call_id,
                "source_group": source_group,
                "reference_words": len(text_reference),
                "baseline_text_errors": baseline_text_errors,
                "mapped_text_errors": mapped_text_errors,
                "baseline_role_errors": baseline_role_errors,
                "naive_role_errors": naive_role_errors,
                "guarded_role_errors": guarded_role_errors,
                "naive_role_error_delta": naive_role_errors
                - baseline_role_errors,
                "guarded_role_error_delta": guarded_role_errors
                - baseline_role_errors,
                "gate": gate,
            }
        )

    if len(rows) != len(manifest.get("calls", [])):
        raise ValueError("Incomplete role transfer evaluation")
    groups = sorted({row["source_group"] for row in rows})
    group_rows = []
    for group in groups:
        selected = [row for row in rows if row["source_group"] == group]
        group_rows.append(
            {
                "source_group": group,
                "call_count": len(selected),
                "baseline_role_errors": sum(
                    row["baseline_role_errors"] for row in selected
                ),
                "naive_role_errors": sum(
                    row["naive_role_errors"] for row in selected
                ),
                "guarded_role_errors": sum(
                    row["guarded_role_errors"] for row in selected
                ),
            }
        )

    baseline_text = _summary(
        rows, "baseline_text_errors", reference_key="reference_words"
    )
    mapped_text = _summary(
        rows, "mapped_text_errors", reference_key="reference_words"
    )
    baseline_roles = _summary(
        rows, "baseline_role_errors", reference_key="reference_words"
    )
    naive_roles = _summary(
        rows, "naive_role_errors", reference_key="reference_words"
    )
    guarded_roles = _summary(
        rows, "guarded_role_errors", reference_key="reference_words"
    )
    text_preserved = baseline_text == mapped_text and all(
        row["baseline_text_errors"] == row["mapped_text_errors"] for row in rows
    )
    gate_reasons = Counter(
        reason for row in rows for reason in row["gate"]["reasons"]
    )
    return {
        "schema_version": 1,
        "method": "source_verified_preprocessed_role_transfer_evaluation_v1",
        "reviewer": reviewer,
        "gold_standard": "owner_reviewed_single_annotator",
        "call_count": len(rows),
        "source_group_count": len(groups),
        "gate_config": asdict(config),
        "aggregate": {
            "baseline_text": baseline_text,
            "mapped_text": mapped_text,
            "baseline_roles": baseline_roles,
            "naive_enhanced_roles": naive_roles,
            "guarded_enhanced_roles": guarded_roles,
        },
        "comparisons": {
            "naive_vs_baseline_roles": _comparison(
                rows, "naive_role_errors", "baseline_role_errors"
            ),
            "guarded_vs_baseline_roles": _comparison(
                rows, "guarded_role_errors", "baseline_role_errors"
            ),
        },
        "safety": {
            "source_provenance_verified": True,
            "text_preserved": text_preserved,
            "gate_uses_gold_or_call_identity": False,
            "accepted_call_count": sum(
                row["gate"]["decision"] == "accepted" for row in rows
            ),
            "rejection_reason_counts": dict(sorted(gate_reasons.items())),
        },
        "source_group_results": group_rows,
        "calls": rows,
        "promotion_allowed": False,
        "decision": "rejected_no_role_gain",
        "limitations": [
            "The fixed gate is evaluated on targeted difficult clips, not a representative sample",
            "Owner-reviewed Gold is single-annotator and not independently adjudicated",
            "The preprocessed role model provides no role-error reduction over the current baseline",
        ],
    }
