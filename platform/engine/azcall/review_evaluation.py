from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

from .evaluation import aggregate_evaluations, evaluate_prediction, validate_gold
from .owner_gold import normalize_owner_gold


def _selected_model_labels(models: list[str]) -> list[str]:
    selected: list[str] = []
    for raw in models:
        label = str(raw).strip()
        if not label or len(label) > 160 or any(ord(character) < 32 for character in label):
            raise ValueError("Model label must use 1-160 printable characters")
        if label not in selected:
            selected.append(label)
    return selected


def _model_output_key(label: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", label):
        return label
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-._").lower()
    slug = (slug or "model")[:48].rstrip("-._")
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


def _read_manifest(packet_dir: Path) -> dict:
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    if manifest.get("private") is not True or manifest.get("schema_version") != 1:
        raise ValueError("A private schema-v1 review packet is required")
    if not isinstance(manifest.get("calls"), list) or not manifest["calls"]:
        raise ValueError("Review packet has no calls")
    return manifest


def _embedded_candidate_prediction(call: dict, model: str) -> dict | None:
    """Recover text/role evaluation data when a private packet omits raw predictions.

    Targeted review packets already carry the exact candidate segments shown to the
    reviewer.  Some transport-safe packet exports intentionally omit the larger
    ``predictions/`` tree, so text evaluation should fall back to those segments
    instead of failing.  Diarization metrics are deliberately left unsupported:
    transcript segments are not a substitute for the model's diarization turns.
    """
    candidates = call.get("candidates")
    if not isinstance(candidates, dict):
        return None
    if model not in candidates:
        return None
    raw_segments = candidates[model]
    if not isinstance(raw_segments, list):
        raise ValueError(f"Embedded candidate {model} segments must be a list")

    segments: list[dict] = []
    for index, raw_segment in enumerate(raw_segments):
        if not isinstance(raw_segment, dict):
            raise ValueError(
                f"Embedded candidate {model} has an invalid segment at index {index}"
            )
        try:
            start = float(raw_segment["start"])
            end = float(raw_segment["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Embedded candidate {model} has invalid timing at index {index}"
            ) from error
        if end <= start:
            raise ValueError(
                f"Embedded candidate {model} has non-positive timing at index {index}"
            )
        segment = dict(raw_segment)
        segment["start"] = start
        segment["end"] = end
        segment["text"] = str(segment.get("text", ""))
        segments.append(segment)

    return {
        "source_id": call.get("source_id"),
        "operator_name": None,
        "transcript": {
            "text": " ".join(
                str(segment.get("text", "")).strip()
                for segment in segments
                if str(segment.get("text", "")).strip()
            ),
            "segments": segments,
        },
        "evaluation_capabilities": {
            "source": "embedded_candidate_segments",
            "text": True,
            "segment_roles": True,
            "time_alignment": True,
            "diarization": False,
        },
    }


def _remove_unsupported_diarization_metrics(
    result: dict,
    *,
    reason: str = "prediction_has_no_diarization_evidence",
) -> None:
    result["diarization"] = {
        "evaluation_status": "unavailable",
        "reason": reason,
        "diarization_error_rate": None,
        "non_overlap_diarization_error_rate": None,
        "speaker_jaccard_error_rate": None,
        "missed_speech_rate": None,
        "false_alarm_rate": None,
        "speaker_confusion_rate": None,
        "overlap_recall": None,
        "scored_speech_sec": 0.0,
        "scored_frames": 0,
        "coarse_timing_excluded_sec": None,
        "frame_sec": None,
        "collar_sec": None,
    }


def _write_json_if_changed(path: Path, payload: dict) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        if path.is_file() and path.read_text(encoding="utf-8") == rendered:
            return
    except OSError:
        pass
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(rendered, encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            try:
                if path.is_file() and path.read_text(encoding="utf-8") == rendered:
                    temporary.unlink(missing_ok=True)
                    return
            except OSError:
                pass
            if attempt == 4:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(0.02 * (attempt + 1))


def promotion_gate(aggregate: dict) -> dict:
    """Apply explicit business-quality gates to adjudicated aggregate metrics."""
    metrics = aggregate.get("metrics", {})

    def value(metric: str, statistic: str) -> float | None:
        summary = metrics.get(metric)
        if not isinstance(summary, dict):
            return None
        raw = summary.get(statistic)
        return float(raw) if isinstance(raw, (int, float)) else None

    def aggregate_value(field: str) -> float | None:
        raw = aggregate.get(field)
        return float(raw) if isinstance(raw, (int, float)) else None

    checks = {
        "micro_transcript_accuracy_at_least_85pct": (
            aggregate_value("micro_wer"),
            "max",
            0.15,
        ),
        "micro_speaker_attributed_accuracy_at_least_80pct": (
            aggregate_value("micro_speaker_attributed_wer"),
            "max",
            0.20,
        ),
        "micro_numeric_entity_accuracy_at_least_95pct": (
            aggregate_value("micro_numeric_entity_error_rate"),
            "max",
            0.05,
        ),
        "median_transcript_accuracy_at_least_80pct": (
            value("wer", "median"),
            "max",
            0.20,
        ),
        "p90_transcript_accuracy_at_least_75pct": (
            value("wer", "p90"),
            "max",
            0.25,
        ),
        "median_speaker_attributed_accuracy_at_least_80pct": (
            value("speaker_attributed_wer", "median"),
            "max",
            0.20,
        ),
        "median_non_overlap_transcript_accuracy_at_least_85pct": (
            value("non_overlap_wer", "median"),
            "max",
            0.15,
        ),
        "median_clear_speech_accuracy_at_least_85pct": (
            value("clear_speech_wer", "median"),
            "max",
            0.15,
        ),
        "p90_overlap_transcript_accuracy_at_least_80pct": (
            value("overlap_wer", "p90"),
            "max",
            0.20,
        ),
        "p90_overlap_speaker_attributed_accuracy_at_least_80pct": (
            value("overlap_speaker_attributed_wer", "p90"),
            "max",
            0.20,
        ),
        "mean_numeric_entity_accuracy_at_least_95pct": (
            value("numeric_entity_error_rate", "mean"),
            "max",
            0.05,
        ),
        "median_non_overlap_der_at_most_10pct": (
            value("non_overlap_diarization_error_rate", "median"),
            "max",
            0.10,
        ),
        "mean_overlap_recall_at_least_80pct": (
            value("overlap_recall", "mean"),
            "min",
            0.80,
        ),
    }
    rendered: dict[str, dict] = {}
    for name, (observed, direction, threshold) in checks.items():
        passed = observed is not None and (
            observed <= threshold if direction == "max" else observed >= threshold
        )
        rendered[name] = {
            "passed": passed,
            "observed": observed,
            "operator": "<=" if direction == "max" else ">=",
            "threshold": threshold,
        }
    failed = [name for name, check in rendered.items() if not check["passed"]]
    return {
        "decision": "promotion_eligible" if not failed else "promotion_blocked",
        "failed_checks": failed,
        "checks": rendered,
    }


def scoped_promotion_gate(aggregate: dict, *, targeted: bool) -> dict:
    gate = promotion_gate(aggregate)
    if targeted:
        gate["metric_decision"] = gate["decision"]
        gate["decision"] = "diagnostic_only"
        gate["scope_blockers"] = ["TARGETED_DISAGREEMENT_SAMPLE_NOT_REPRESENTATIVE"]
    else:
        gate["scope_blockers"] = []
    return gate


def _owner_reviewer_id(value: str) -> str:
    reviewer = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", reviewer):
        raise ValueError("Owner reviewer must use 1-64 safe identifier characters")
    return reviewer


def evaluate_review_packet(
    packet_dir: Path,
    models: list[str],
    *,
    owner_reviewer: str | None = None,
    prediction_sets: dict[str, Path] | None = None,
) -> dict:
    packet_dir = packet_dir.resolve()
    manifest = _read_manifest(packet_dir)
    targeted = manifest.get("targeted") is True
    representative = manifest.get("representative") is True
    difficulty_enriched = targeted and not representative
    evaluation_scope = (
        "representative_speech_time_holdout"
        if representative
        else (
            "targeted_cross_model_disagreement_clips"
            if difficulty_enriched
            else "complete_packet_calls"
        )
    )
    external_predictions = {
        str(label): path.resolve() for label, path in (prediction_sets or {}).items()
    }
    available = set(manifest.get("model_names", [])) | set(external_predictions)
    selected = _selected_model_labels(models)
    if not selected:
        raise ValueError("At least one model is required")
    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(f"Models are not present in packet: {unknown}")

    reviewer = _owner_reviewer_id(owner_reviewer) if owner_reviewer else None
    source_gold_root = (
        packet_dir / "gold" / "drafts" / reviewer
        if reviewer
        else packet_dir / "gold" / "adjudicated"
    )
    missing_gold = [
        call["call_id"]
        for call in manifest["calls"]
        if not (source_gold_root / f"{call['call_id']}.json").is_file()
    ]
    if missing_gold:
        label = "Owner-reviewed" if reviewer else "Adjudicated"
        raise ValueError(
            f"{label} gold is incomplete: {len(missing_gold)} call(s) missing "
            f"({', '.join(missing_gold)})"
        )

    output_root = packet_dir / "evaluation"
    output_root.mkdir(exist_ok=True)
    evaluation_root = output_root
    normalized_gold_root: Path | None = None
    if reviewer:
        evaluation_root = output_root / f"owner-reviewed-{reviewer}"
        normalized_gold_root = packet_dir / "gold" / "owner-reviewed" / reviewer
        normalized_gold_root.mkdir(parents=True, exist_ok=True)
    evaluation_root.mkdir(exist_ok=True)
    model_reports: dict[str, dict] = {}
    for model in selected:
        evaluations: list[dict] = []
        call_results: list[dict] = []
        manifest_pairs: list[dict] = []
        prediction_source_counts: dict[str, int] = {}
        model_output_key = _model_output_key(model)
        model_dir = evaluation_root / model_output_key
        model_dir.mkdir(exist_ok=True)
        for call in manifest["calls"]:
            prediction_relative = call.get("prediction_files", {}).get(model)
            prediction_path: Path | None = None
            prediction_source = "prediction_file"
            if model in external_predictions:
                prediction_path = external_predictions[model] / f"{call['call_id']}.json"
                if not prediction_path.is_file():
                    raise ValueError(
                        f"External model {model} is missing {call['call_id']}.json"
                    )
                prediction_source = "external_prediction_file"
                prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
            else:
                if not prediction_relative:
                    raise ValueError(
                        f"Packet call {call['call_id']} has no prediction for model {model}"
                    )
                prediction_path = packet_dir / prediction_relative
                if prediction_path.is_file():
                    prediction = json.loads(
                        prediction_path.read_text(encoding="utf-8")
                    )
                else:
                    embedded = _embedded_candidate_prediction(call, model)
                    if embedded is None:
                        raise ValueError(
                            f"Packet prediction file is missing and no embedded "
                            f"candidate is available for {model} / {call['call_id']}"
                        )
                    prediction = embedded
                    prediction_path = None
                    prediction_source = "embedded_candidate_segments"
            prediction_source_counts[prediction_source] = (
                prediction_source_counts.get(prediction_source, 0) + 1
            )
            source_gold_path = source_gold_root / f"{call['call_id']}.json"
            gold = json.loads(source_gold_path.read_text(encoding="utf-8"))
            normalization_audit = None
            if reviewer:
                gold, normalization_audit = normalize_owner_gold(gold)
                assert normalized_gold_root is not None
                gold_path = normalized_gold_root / f"{call['call_id']}.json"
                _write_json_if_changed(gold_path, gold)
            else:
                gold_path = source_gold_path
            validate_gold(gold)
            result = evaluate_prediction(prediction, gold)
            capabilities = prediction.get("evaluation_capabilities")
            if isinstance(capabilities, dict) and capabilities.get("diarization") is False:
                _remove_unsupported_diarization_metrics(
                    result,
                    reason=(
                        f"{capabilities.get('source', 'prediction')}"
                        "_has_no_diarization_evidence"
                    ),
                )
            evaluations.append(result)
            call_result = {
                "call_id": call["call_id"],
                "prediction_source": prediction_source,
                "metrics": result,
            }
            if normalization_audit is not None:
                call_result["gold_normalization"] = normalization_audit
            call_results.append(call_result)
            manifest_pairs.append(
                {
                    "prediction": (
                        os.path.relpath(prediction_path, model_dir).replace("\\", "/")
                        if prediction_path is not None
                        else (
                            "tasks.json#calls/"
                            f"{call['call_id']}/candidates/{model}"
                        )
                    ),
                    "prediction_source": prediction_source,
                    "gold": os.path.relpath(gold_path, model_dir).replace("\\", "/"),
                }
            )
        aggregate = aggregate_evaluations(
            evaluations,
            require_production_eligible=reviewer is None,
        )
        gate = scoped_promotion_gate(aggregate, targeted=difficulty_enriched)
        if reviewer:
            gate["gold_standard"] = "owner_reviewed_single_annotator"
            gate["independent_adjudication"] = False
            gate["owner_reviewer"] = reviewer
            gate.setdefault("scope_limitations", []).append(
                "SINGLE_OWNER_REVIEW_NOT_INDEPENDENTLY_ADJUDICATED"
            )
            if not difficulty_enriched:
                gate["metric_decision"] = gate["decision"]
                gate["decision"] = "owner_calibration_only"
        report = {
            "schema_version": 1,
            "private": True,
            "model": model,
            "gold_standard": (
                "owner_reviewed_single_annotator" if reviewer else "adjudicated"
            ),
            "evaluation_scope": evaluation_scope,
            "prediction_sources": prediction_source_counts,
            "aggregate": aggregate,
            "promotion_gate": gate,
            "calls": call_results,
        }
        (model_dir / "manifest.json").write_text(
            json.dumps(
                {"schema_version": 1, "pairs": manifest_pairs},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (model_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        model_reports[model] = {
            "evaluation_scope": evaluation_scope,
            "prediction_sources": prediction_source_counts,
            "aggregate": aggregate,
            "promotion_gate": gate,
            "metrics_file": (
                (evaluation_root / model_output_key / "metrics.json")
                .relative_to(packet_dir)
                .as_posix()
            ),
        }
    summary = {
        "schema_version": 1,
        "private": True,
        "call_count": len(manifest["calls"]),
        "gold_standard": (
            "owner_reviewed_single_annotator" if reviewer else "adjudicated"
        ),
        "owner_reviewer": reviewer,
        "external_prediction_sets": {
            label: str(path) for label, path in external_predictions.items()
        },
        "evaluation_scope": evaluation_scope,
        "models": model_reports,
    }
    (evaluation_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
