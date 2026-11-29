"""Run a private Gold packet through the live production API with safe resume.

Only full private API results are written.  Audio and transcript contents are
never printed, and every submission uses a stable content-based idempotency key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from batch_process_sounds_2 import (
    ProductionApi,
    load_env,
    request_json,
    safe_float,
    safe_int,
    tenant_credentials,
)


Json = dict[str, Any]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def audio_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_packet(packet_dir: Path) -> tuple[Json, list[Json]]:
    manifest_path = packet_dir / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise RuntimeError("Expected a schema-v1 packet manifest")
    if manifest.get("private") is not True:
        raise RuntimeError("This runner requires a private review packet")
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        raise RuntimeError("Packet has no calls")

    seen: set[str] = set()
    resolved: list[Json] = []
    for raw_call in calls:
        if not isinstance(raw_call, dict):
            raise RuntimeError("Packet contains an invalid call entry")
        call_id = str(raw_call.get("call_id", ""))
        if not call_id or call_id in seen:
            raise RuntimeError(f"Invalid or duplicate call id: {call_id!r}")
        seen.add(call_id)
        relative = raw_call.get("audio_file")
        if not isinstance(relative, str) or not relative:
            raise RuntimeError(f"{call_id} has no audio_file")
        audio_path = (packet_dir / relative).resolve()
        try:
            audio_path.relative_to(packet_dir.resolve())
        except ValueError as error:
            raise RuntimeError(f"{call_id} audio escapes the packet directory") from error
        if not audio_path.is_file():
            raise RuntimeError(f"Missing audio for {call_id}: {audio_path}")
        resolved.append({**raw_call, "_audio_path": audio_path})
    return manifest, resolved


def read_state(path: Path) -> Json:
    if not path.is_file():
        return {"schema_version": 1, "jobs": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError(f"Invalid resume state: {path}")
    if not isinstance(payload.get("jobs"), dict):
        raise RuntimeError(f"Invalid jobs map in resume state: {path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=21600)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument(
        "--idempotency-prefix",
        default="gold-v1",
        help="Stable run/configuration prefix used in API idempotency keys.",
    )
    parser.add_argument(
        "--call",
        action="append",
        dest="call_ids",
        help="Run one call id; repeat for multiple calls. Defaults to the whole packet.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    packet_dir = args.packet.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _, calls = read_packet(packet_dir)

    selected = set(args.call_ids or [])
    known = {str(call["call_id"]) for call in calls}
    unknown = sorted(selected - known)
    if unknown:
        raise RuntimeError(f"Unknown packet call id(s): {', '.join(unknown)}")
    if selected:
        calls = [call for call in calls if call["call_id"] in selected]

    env = load_env(args.env_file)
    api_key, pii_key = tenant_credentials(env)
    api = ProductionApi(args.endpoint, api_key, pii_key)
    health = request_json(f"{args.endpoint.rstrip('/')}/health", timeout=20)
    print(
        f"Production API ready: pipeline={health.get('pipeline_version', 'unknown')} "
        f"cloud_ensemble={health.get('cloud_ensemble_enabled', False)} calls={len(calls)}",
        flush=True,
    )

    state_path = output_dir / "run-state.json"
    state = read_state(state_path)
    state.update(
        {
            "schema_version": 1,
            "packet": str(packet_dir),
            "pipeline_version": health.get("pipeline_version"),
            "idempotency_prefix": args.idempotency_prefix,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    jobs: Json = state["jobs"]
    completed: set[str] = set()

    for index, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        raw_path = output_dir / f"{call_id}.json"
        digest = audio_digest(Path(call["_audio_path"]))
        existing = jobs.get(call_id)
        if raw_path.is_file():
            if isinstance(existing, dict) and existing.get("audio_sha256") not in {
                None,
                digest,
            }:
                raise RuntimeError(f"Audio changed for cached call {call_id}")
            completed.add(call_id)
            if not isinstance(existing, dict):
                jobs[call_id] = {
                    "audio_sha256": digest,
                    "status": "succeeded",
                    "result_file": raw_path.name,
                }
            print(f"[{index:02d}/{len(calls):02d}] cached {call_id}", flush=True)
            continue
        if isinstance(existing, dict) and existing.get("audio_sha256") != digest:
            raise RuntimeError(f"Audio changed for resumed call {call_id}")
        if not isinstance(existing, dict) or not existing.get("job_id"):
            attempt = 0
            idempotency = (
                f"{args.idempotency_prefix}-{call_id}-{digest[:16]}-r{attempt}"
            )
            job_id = api.submit(Path(call["_audio_path"]), "Operator", idempotency)
            jobs[call_id] = {
                "audio_sha256": digest,
                "job_id": job_id,
                "attempt": attempt,
                "status": "queued",
                "idempotency_key": idempotency,
            }
            state["updated_at"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            )
            atomic_json(state_path, state)
            print(f"[{index:02d}/{len(calls):02d}] queued {call_id} -> {job_id}", flush=True)
        else:
            print(
                f"[{index:02d}/{len(calls):02d}] resumed {call_id} "
                f"status={existing.get('status', 'unknown')}",
                flush=True,
            )

    deadline = time.monotonic() + args.timeout_seconds
    last_heartbeat = 0.0
    while len(completed) < len(calls):
        if time.monotonic() > deadline:
            pending = sorted(
                str(call["call_id"])
                for call in calls
                if str(call["call_id"]) not in completed
            )
            raise RuntimeError(
                f"Timed out with {len(pending)} selected call(s) pending: "
                f"{', '.join(pending)}"
            )

        for call in calls:
            call_id = str(call["call_id"])
            if call_id in completed:
                continue
            job = jobs[call_id]
            try:
                status = api.status(str(job["job_id"]))
            except (OSError, RuntimeError) as error:
                poll_errors = safe_int(job.get("poll_error_count")) + 1
                job["poll_error_count"] = poll_errors
                job["last_poll_error"] = type(error).__name__
                atomic_json(state_path, state)
                if poll_errors > 30:
                    raise RuntimeError(
                        f"{call_id} API polling failed {poll_errors} consecutive times"
                    ) from error
                if poll_errors == 1 or poll_errors % 5 == 0:
                    print(
                        f"{call_id}: transient API polling error "
                        f"({type(error).__name__}, retry {poll_errors}/30)",
                        flush=True,
                    )
                continue
            job.pop("poll_error_count", None)
            job.pop("last_poll_error", None)
            next_status = str(status.get("status", "unknown"))
            if next_status != job.get("status"):
                job["status"] = next_status
                job["updated_at"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                atomic_json(state_path, state)
                print(
                    f"[{len(completed):02d}/{len(calls):02d}] {call_id}: {next_status}",
                    flush=True,
                )
            if next_status == "failed":
                attempt = safe_int(job.get("attempt"))
                if attempt >= args.retries:
                    raise RuntimeError(
                        f"{call_id} failed after {attempt} retries: "
                        f"{status.get('error_code') or status.get('detail') or 'unknown error'}"
                    )
                attempt += 1
                digest = str(job["audio_sha256"])
                idempotency = (
                    f"{args.idempotency_prefix}-{call_id}-{digest[:16]}-r{attempt}"
                )
                job.update(
                    {
                        "job_id": api.submit(
                            Path(call["_audio_path"]), "Operator", idempotency
                        ),
                        "attempt": attempt,
                        "status": "queued",
                        "idempotency_key": idempotency,
                    }
                )
                atomic_json(state_path, state)
                print(f"  retry {attempt} -> {job['job_id']}", flush=True)
                continue
            if next_status != "succeeded":
                continue

            try:
                result = api.result(str(job["job_id"]))
            except (OSError, RuntimeError) as error:
                result_errors = safe_int(job.get("result_error_count")) + 1
                job["result_error_count"] = result_errors
                job["last_result_error"] = type(error).__name__
                atomic_json(state_path, state)
                if result_errors > 10:
                    raise RuntimeError(
                        f"{call_id} result retrieval failed {result_errors} times"
                    ) from error
                if result_errors == 1 or result_errors % 5 == 0:
                    print(
                        f"{call_id}: transient result retrieval error "
                        f"({type(error).__name__}, retry {result_errors}/10)",
                        flush=True,
                    )
                continue
            job.pop("result_error_count", None)
            job.pop("last_result_error", None)
            raw_path = output_dir / f"{call_id}.json"
            atomic_json(raw_path, result)
            job.update(
                {
                    "status": "succeeded",
                    "result_file": raw_path.name,
                    "pipeline_version": result.get("pipeline_version"),
                    "ensemble_status": (result.get("ensemble") or {}).get("status"),
                    "reported_cost_usd": safe_float(
                        (result.get("ensemble") or {}).get("reported_cost")
                    ),
                }
            )
            atomic_json(state_path, state)
            completed.add(call_id)
            print(
                f"[{len(completed):02d}/{len(calls):02d}] done {call_id}: "
                f"cost=${job['reported_cost_usd']:.4f}",
                flush=True,
            )

        now = time.monotonic()
        if now - last_heartbeat >= 15 and len(completed) < len(calls):
            selected_jobs = [jobs[str(call["call_id"])] for call in calls]
            processing = sum(job.get("status") == "processing" for job in selected_jobs)
            queued = sum(job.get("status") == "queued" for job in selected_jobs)
            print(
                f"Progress: {len(completed)}/{len(calls)} complete, "
                f"{processing} processing, {queued} queued",
                flush=True,
            )
            last_heartbeat = now
        if len(completed) < len(calls):
            time.sleep(args.poll_seconds)

    state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_json(state_path, state)
    total_cost = sum(
        safe_float(jobs[str(call["call_id"])].get("reported_cost_usd")) for call in calls
    )
    print(
        f"Completed {len(calls)} Gold calls through the production API. "
        f"Reported cloud cost: ${total_cost:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
