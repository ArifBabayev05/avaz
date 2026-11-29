from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .hybrid_stt import normalize_result_word_timings
from .production_ensemble import (
    MEASURED_ROUTE_READY_STATUSES,
    ProductionEnsembleEnhancer,
    configuration_digest,
    production_ensemble_config_from_env,
    safe_configuration,
)


TRANSPORT_ONLY_CONFIGURATION_KEYS = {"max_provider_attempts"}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _measured_route_complete(result: dict) -> bool:
    ensemble = result.get("ensemble", {})
    configuration = ensemble.get("configuration", {})
    if not isinstance(configuration, dict) or not configuration.get(
        "require_measured_route", False
    ):
        return True
    return (
        ensemble.get("measured_route", {}).get("status")
        in MEASURED_ROUTE_READY_STATUSES
    )


def _provider_failures_cacheable(ensemble: dict) -> bool:
    failure_count = int(ensemble.get("provider_failure_count") or 0)
    if failure_count == 0:
        return True
    failures = ensemble.get("provider_failures")
    return (
        failure_count == 1
        and isinstance(failures, list)
        and len(failures) == 1
        and failures[0].get("error_code") == "PROVIDER_CONTENT_FILTERED"
        and ensemble.get("measured_route", {}).get("status")
        == "ready_with_guarded_provider_fallback"
    )


def _cached_result(
    path: Path,
    *,
    source_id: str,
    expected_configuration_digest: str,
    expected_configuration: dict | None = None,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ensemble = result.get("ensemble", {})
    if (
        result.get("source_id") != source_id
        or result.get("selected_pass") != "cloud_ensemble"
        or not _provider_failures_cacheable(ensemble)
        or not _measured_route_complete(result)
    ):
        return None
    if not _configuration_matches(
        ensemble,
        expected_configuration_digest=expected_configuration_digest,
        expected_configuration=expected_configuration,
    ):
        return None
    return result


def _configuration_matches(
    ensemble: dict,
    *,
    expected_configuration_digest: str,
    expected_configuration: dict | None,
) -> bool:
    if ensemble.get("configuration_digest") == expected_configuration_digest:
        return True
    stored = ensemble.get("configuration")
    if not isinstance(stored, dict) or expected_configuration is None:
        return False
    return {
        key: value
        for key, value in stored.items()
        if key not in TRANSPORT_ONLY_CONFIGURATION_KEYS
    } == {
        key: value
        for key, value in expected_configuration.items()
        if key not in TRANSPORT_ONLY_CONFIGURATION_KEYS
    }


def _summary_row(call_id: str, result: dict, *, cached: bool) -> dict:
    ensemble = result.get("ensemble", {})
    role_audit = ensemble.get("role_audit", {})
    transcript = result.get("transcript", {})
    word_count = sum(
        len(segment.get("words", []))
        for segment in transcript.get("segments", [])
    )
    return {
        "call_id": call_id,
        "source_id": result.get("source_id"),
        "cached": cached,
        "selected_pass": result.get("selected_pass"),
        "ensemble_status": ensemble.get("status"),
        "measured_route_status": ensemble.get("measured_route", {}).get("status"),
        "provider_failure_count": ensemble.get("provider_failure_count"),
        "word_count": word_count,
        "review_region_count": int(
            ensemble.get("adjudication", {}).get("review_region_count") or 0
        ),
        "role_unanimous_segment_count": int(
            role_audit.get("unanimous_segment_count") or 0
        ),
        "role_context_resolved_segment_count": int(
            role_audit.get("context_resolved_segment_count") or 0
        ),
        "role_review_segment_count": int(
            role_audit.get("review_segment_count") or 0
        ),
        "guard_finding_count": len(ensemble.get("guard_findings", [])),
        "reported_cost": ensemble.get("reported_cost"),
        "elapsed_sec": ensemble.get("elapsed_sec"),
    }


def _stored_result_for_summary(
    path: Path,
    *,
    source_id: str,
    expected_configuration_digest: str,
    expected_configuration: dict | None = None,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ensemble = result.get("ensemble", {})
    if result.get("source_id") != source_id or not _configuration_matches(
        ensemble,
        expected_configuration_digest=expected_configuration_digest,
        expected_configuration=expected_configuration,
    ):
        return None
    return result


def _all_summary_rows(
    *,
    output_root: Path,
    manifest_calls: list[dict],
    expected_configuration_digest: str,
    expected_configuration: dict | None = None,
    processed_call_ids: set[str],
) -> list[dict]:
    rows: list[dict] = []
    for task in manifest_calls:
        call_id = str(task["call_id"])
        result = _stored_result_for_summary(
            output_root / f"{call_id}.json",
            source_id=str(task["source_id"]),
            expected_configuration_digest=expected_configuration_digest,
            expected_configuration=expected_configuration,
        )
        if result is not None:
            rows.append(
                _summary_row(
                    call_id,
                    result,
                    cached=call_id not in processed_call_ids,
                )
            )
    return rows


def _write_summary(path: Path, *, digest: str, rows: list[dict]) -> None:
    _write_json(
        path,
        {
            "schema_version": 1,
            "configuration_digest": digest,
            "call_count": len(rows),
            "completed_without_provider_failure_count": sum(
                row["provider_failure_count"] == 0 for row in rows
            ),
            "total_reported_cost": round(
                sum(float(row["reported_cost"] or 0.0) for row in rows), 8
            ),
            "calls": rows,
            "accuracy_status": "awaiting_adjudicated_human_gold",
        },
    )


def _role_audit_repairable(result: dict | None) -> bool:
    if result is None or result.get("selected_pass") != "cloud_ensemble":
        return False
    failures = result.get("ensemble", {}).get("provider_failures", [])
    return bool(failures) and all(
        failure.get("stage") == "role_audit" for failure in failures
    )


def _review_segments(result: dict) -> list[dict]:
    return [
        {
            "start": round(float(segment.get("start", 0.0)), 3),
            "end": round(float(segment.get("end", 0.0)), 3),
            "role": str(segment.get("role") or "unknown"),
            "text": str(segment.get("text") or "").strip(),
        }
        for segment in result.get("transcript", {}).get("segments", [])
        if str(segment.get("text") or "").strip()
    ]


def _export_results_to_packet(
    *,
    packet: Path,
    output_root: Path,
    manifest: dict,
    expected_configuration_digest: str,
    expected_configuration: dict,
    label: str,
) -> dict:
    if manifest.get("private") is not True:
        raise ValueError("Production transcripts can only be exported to a private packet")
    if not label.strip():
        raise ValueError("Production review label cannot be empty")

    prediction_directory = f"production-ensemble-{expected_configuration_digest}"
    stale_labels: set[str] = set()
    for task in manifest.get("calls", []):
        call_id = str(task["call_id"])
        legacy_path = f"predictions/production-ensemble-v1/{call_id}.json"
        stale_labels.update(
            candidate_label
            for candidate_label, candidate_path in task.get(
                "prediction_files", {}
            ).items()
            if candidate_path == legacy_path
        )

    for task in manifest.get("calls", []):
        for field in (
            "prediction_files",
            "candidates",
            "candidate_role_identity",
            "candidate_metadata",
        ):
            values = task.get(field)
            if isinstance(values, dict):
                for stale_label in stale_labels:
                    values.pop(stale_label, None)

    ready: list[tuple[dict, dict]] = []
    for task in manifest.get("calls", []):
        call_id = str(task["call_id"])
        result = _stored_result_for_summary(
            output_root / f"{call_id}.json",
            source_id=str(task["source_id"]),
            expected_configuration_digest=expected_configuration_digest,
            expected_configuration=expected_configuration,
        )
        failure_count = (result or {}).get("ensemble", {}).get(
            "provider_failure_count"
        )
        if result is None or failure_count != 0 or not _measured_route_complete(result):
            raise ValueError(
                f"Production result is incomplete and cannot be exported: {call_id}"
            )
        ready.append((task, result))

    prediction_root = packet / "predictions" / prediction_directory
    prediction_root.mkdir(parents=True, exist_ok=True)
    for task, result in ready:
        call_id = str(task["call_id"])
        private_copy = copy.deepcopy(result)
        private_copy.setdefault("audio", {})["path"] = f"packet://{call_id}"
        prediction_relative = f"predictions/{prediction_directory}/{call_id}.json"
        _write_json(packet / prediction_relative, private_copy)
        task.setdefault("prediction_files", {})[label] = prediction_relative
        task.setdefault("candidates", {})[label] = _review_segments(result)

        ensemble = result["ensemble"]
        role_audit = ensemble.get("role_audit", {})
        task.setdefault("candidate_role_identity", {})[label] = {
            "source": (
                "three_model_text_role_consensus_with_guarded_context_resolver"
            ),
            "verified": False,
            "provider_native_labels_returned": True,
            "provider_role_source_verified": True,
            "requires_human_gold": True,
            "requires_human_review": bool(
                role_audit.get("review_segment_count", 0)
            ),
            "role_unanimous_segment_count": role_audit.get(
                "unanimous_segment_count", 0
            ),
            "role_context_resolved_segment_count": role_audit.get(
                "context_resolved_segment_count", 0
            ),
            "role_review_segment_count": role_audit.get(
                "review_segment_count", 0
            ),
        }
        selection = ensemble.get("selection", {})
        adjudication = ensemble.get("adjudication", {})
        task.setdefault("candidate_metadata", {})[label] = {
            "primary_model": selection.get("primary_model"),
            "selected_models": selection.get("selected_models", []),
            "excluded_models": selection.get("excluded_models", []),
            "applied_change_count": adjudication.get("applied_change_count", 0),
            "review_region_count": adjudication.get("review_region_count", 0),
            "sequence_match_ratio": ensemble.get("alignment", {}).get(
                "sequence_match_ratio"
            ),
            "provider_failure_count": 0,
            "ensemble_status": ensemble.get("status"),
            "accuracy_status": ensemble.get("accuracy_status"),
        }

    manifest["model_names"] = [
        model
        for model in manifest.get("model_names", [])
        if model != label and model not in stale_labels
    ] + [label]
    _write_json(packet / "tasks.json", manifest)
    return {"label": label, "call_count": len(ready)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the guarded production ensemble over a private packet"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--local-results-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--export-label",
        help="Export all complete results to this private dashboard candidate label",
    )
    args = parser.parse_args()

    config = production_ensemble_config_from_env(args.env_file)
    if config is None:
        raise SystemExit(
            "AZCALL_CLOUD_ENSEMBLE_ENABLED=true is required for this command"
        )
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    packet = Path(args.packet).resolve()
    local_root = Path(args.local_results_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    manifest_calls = list(manifest.get("calls", []))
    requested = set(args.calls or [])
    tasks = [
        call
        for call in manifest_calls
        if not requested or str(call.get("call_id")) in requested
    ]
    if requested:
        missing = sorted(requested - {str(call.get("call_id")) for call in tasks})
        if missing:
            raise SystemExit(f"Unknown packet calls: {missing}")
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("No packet calls selected")

    enhancer = ProductionEnsembleEnhancer(config)
    digest = configuration_digest(config)
    expected_configuration = safe_configuration(config)
    processed_call_ids: set[str] = set()
    for index, task in enumerate(tasks, start=1):
        call_id = str(task["call_id"])
        source_id = str(task["source_id"])
        audio_path = (packet / task["audio_file"]).resolve()
        local_path = local_root / f"{call_id}.json"
        output_path = output_root / f"{call_id}.json"
        if not audio_path.is_file() or not local_path.is_file():
            raise FileNotFoundError(call_id)
        cached = _cached_result(
            output_path,
            source_id=source_id,
            expected_configuration_digest=digest,
            expected_configuration=expected_configuration,
        )
        if cached is not None:
            result = cached
            timing_repairs = normalize_result_word_timings(result)
            cache_label = (
                f"cached-timing-repaired({timing_repairs})"
                if timing_repairs
                else "cached"
            )
            if timing_repairs:
                _write_json(output_path, result)
        else:
            stored = _stored_result_for_summary(
                output_path,
                source_id=source_id,
                expected_configuration_digest=digest,
                expected_configuration=expected_configuration,
            )
            if _role_audit_repairable(stored):
                result = enhancer.repair_role_audits(stored)
                cache_label = "role-audit-repaired"
            else:
                local_result = json.loads(local_path.read_text(encoding="utf-8"))
                if str(local_result.get("source_id")) != source_id:
                    raise ValueError(f"Local result source mismatch: {call_id}")
                result = enhancer(audio_path, local_result)
                cache_label = "processed"
            normalize_result_word_timings(result)
            _write_json(output_path, result)
            processed_call_ids.add(call_id)
        row = _summary_row(call_id, result, cached=cached is not None)
        print(
            f"[{index}/{len(tasks)}] {call_id}: {cache_label} "
            f"status={row['ensemble_status']} words={row['word_count']} "
            f"role_review={row['role_review_segment_count']}",
            flush=True,
        )
        rows = _all_summary_rows(
            output_root=output_root,
            manifest_calls=manifest_calls,
            expected_configuration_digest=digest,
            expected_configuration=expected_configuration,
            processed_call_ids=processed_call_ids,
        )
        _write_summary(output_root / "summary.json", digest=digest, rows=rows)

    if args.export_label:
        exported = _export_results_to_packet(
            packet=packet,
            output_root=output_root,
            manifest=manifest,
            expected_configuration_digest=digest,
            expected_configuration=expected_configuration,
            label=args.export_label,
        )
        print(
            f"exported {exported['call_count']} calls as {exported['label']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
