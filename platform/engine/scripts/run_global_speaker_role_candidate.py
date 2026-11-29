from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from azcall.openrouter_stt import load_env_value
from azcall.role_audit import (
    _global_speaker_digest,
    _global_speakers,
    apply_global_speaker_role_audit_consensus,
    audit_global_speaker_roles,
)
from azcall.stt_benchmark import file_source_id


DEFAULT_MODELS = (
    "openai/gpt-5.4-nano",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash-lite",
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", value).strip("_")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _cached_audit(path: Path, *, result: dict, model: str) -> dict | None:
    if not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    if (
        stored.get("source_id") == result.get("source_id")
        and stored.get("speaker_digest") == _global_speaker_digest(result)
        and stored.get("model") == model
        and len(stored.get("assignments", [])) == 2
    ):
        return stored
    return None


def _audit_with_retries(
    *,
    result: dict,
    api_key: str,
    model: str,
    timeout_sec: float,
    max_attempts: int,
    retry_backoff_sec: float,
) -> dict:
    for attempt in range(1, max_attempts + 1):
        try:
            audit = audit_global_speaker_roles(
                result=result,
                api_key=api_key,
                model=model,
                timeout_sec=timeout_sec,
            )
            audit["attempt_count"] = attempt
            return audit
        except (TimeoutError, urllib.error.URLError):
            if attempt >= max_attempts:
                raise
            time.sleep(retry_backoff_sec * attempt)
    raise AssertionError("retry loop exited without a result")


def _failure_reason(error: Exception) -> str | None:
    if isinstance(error, urllib.error.URLError):
        reason = getattr(error, "reason", None)
        return type(reason).__name__ if reason is not None else None
    if isinstance(error, TimeoutError):
        return "timeout"
    return None


def _load_source_verified_results(
    *, packet: Path, predictions: Path, selected: set[str]
) -> dict[str, dict]:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("Packet has no calls")
    packet_ids = {str(call["call_id"]) for call in calls}
    missing_selected = selected - packet_ids
    if missing_selected:
        raise ValueError(f"Unknown selected calls: {sorted(missing_selected)}")

    results: dict[str, dict] = {}
    for call in calls:
        call_id = str(call["call_id"])
        if selected and call_id not in selected:
            continue
        audio = (packet / str(call["audio_file"])).resolve()
        if not audio.is_file():
            raise FileNotFoundError(audio)
        observed_source_id = file_source_id(audio)
        manifest_source_id = str(call.get("source_id") or observed_source_id)
        if manifest_source_id != observed_source_id:
            raise ValueError(f"Packet source_id mismatch: {call_id}")
        prediction_path = predictions / f"{call_id}.json"
        if not prediction_path.is_file():
            raise FileNotFoundError(prediction_path)
        result = json.loads(prediction_path.read_text(encoding="utf-8"))
        if result.get("source_id") != observed_source_id:
            raise ValueError(f"Prediction source_id mismatch: {call_id}")
        results[call_id] = result
    if not results:
        raise ValueError("No source-verified predictions selected")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a guarded full-dialogue speaker-role candidate"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--minimum-confidence", type=float, default=0.8)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=float, default=1.0)
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    if len(args.models) < 3 or len(set(args.models)) != len(args.models):
        raise ValueError("At least three distinct models are required")
    if not 0 <= args.minimum_confidence <= 1:
        raise ValueError("minimum-confidence must be between zero and one")
    if args.max_attempts < 1:
        raise ValueError("max-attempts must be at least one")
    if args.retry_backoff_sec < 0:
        raise ValueError("retry-backoff-sec cannot be negative")

    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing")
    packet = args.packet.resolve()
    predictions = args.predictions.resolve()
    output_dir = args.output_dir.resolve()
    audit_dir = args.audit_dir.resolve()
    selected = set(args.calls or [])
    results = _load_source_verified_results(
        packet=packet, predictions=predictions, selected=selected
    )
    audit_rows: dict[str, dict[str, dict]] = {call_id: {} for call_id in results}
    cache_hits = 0
    tasks = {}
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        for call_id, result in results.items():
            if len(_global_speakers(result)) != 2:
                continue
            for model in args.models:
                destination = audit_dir / _safe_name(model) / f"{call_id}.json"
                cached = _cached_audit(destination, result=result, model=model)
                if cached is not None:
                    audit_rows[call_id][model] = cached
                    cache_hits += 1
                    continue
                future = pool.submit(
                    _audit_with_retries,
                    result=result,
                    api_key=api_key,
                    model=model,
                    timeout_sec=args.timeout_sec,
                    max_attempts=args.max_attempts,
                    retry_backoff_sec=args.retry_backoff_sec,
                )
                tasks[future] = (call_id, model, destination)

        failures: list[dict] = []
        for future in as_completed(tasks):
            call_id, model, destination = tasks[future]
            try:
                audit = future.result()
                _write_json(destination, audit)
                audit_rows[call_id][model] = audit
            except Exception as error:
                failures.append(
                    {
                        "call_id": call_id,
                        "model": model,
                        "error_type": type(error).__name__,
                        "error_reason": _failure_reason(error),
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    total_cost = 0.0
    for call_id, result in results.items():
        ordered = [
            audit_rows[call_id][model]
            for model in args.models
            if model in audit_rows[call_id]
        ]
        total_cost += sum(
            float(audit.get("usage", {}).get("cost") or 0.0) for audit in ordered
        )
        candidate = json.loads(json.dumps(result, ensure_ascii=False))
        if "role_audit" not in candidate:
            candidate["role_audit"] = candidate.get("ensemble", {}).get(
                "role_audit", {}
            )
        if len(ordered) == len(args.models):
            candidate = apply_global_speaker_role_audit_consensus(
                result=candidate,
                audits=ordered,
                minimum_confidence=args.minimum_confidence,
            )
        _write_json(output_dir / f"{call_id}.json", candidate)
        evidence = candidate.get("global_speaker_role_audit", {})
        rows.append(
            {
                "call_id": call_id,
                "speaker_count": len(_global_speakers(result)),
                "completed_model_count": len(ordered),
                "status": evidence.get(
                    "status",
                    "ineligible" if len(_global_speakers(result)) != 2 else "failed",
                ),
                "minimum_confidence": evidence.get("minimum_confidence"),
            }
        )

    summary = {
        "schema_version": 1,
        "strategy": "three_model_full_dialogue_speaker_role_v1",
        "call_count": len(rows),
        "source_verified_call_count": len(results),
        "models": list(args.models),
        "minimum_confidence": args.minimum_confidence,
        "max_attempts": args.max_attempts,
        "retry_backoff_sec": args.retry_backoff_sec,
        "eligible_call_count": sum(row["speaker_count"] == 2 for row in rows),
        "accepted_call_count": sum(row["status"] == "accepted" for row in rows),
        "review_call_count": sum(row["status"] == "review_required" for row in rows),
        "failed_call_count": len(failures),
        "cache_hit_count": cache_hits,
        "reported_cost": round(total_cost, 8),
        "failures": failures,
        "calls": rows,
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "calls"}, indent=2))


if __name__ == "__main__":
    main()
