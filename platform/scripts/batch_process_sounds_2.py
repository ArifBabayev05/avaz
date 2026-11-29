"""Re-analyze every bundled sounds_2 call through the live production API.

The script deliberately uses the same API/worker route as a dashboard upload. It
does not run a second, laptop-specific pipeline and it never substitutes a
global quality score when a call has no score of its own.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any


Json = dict[str, Any]


def get_operator_name(filename: str) -> str:
    match = re.match(r"(OPERATOR_\d+)", filename, re.IGNORECASE)
    return match.group(1).replace("_", " ").title() if match else "Operator"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key.strip()] = value
    return values


def tenant_credentials(env: dict[str, str]) -> tuple[str, str]:
    tenant_keys = json.loads(env.get("AZCALL_TENANT_KEYS_JSON", "{}"))
    pii_keys = json.loads(env.get("AZCALL_TENANT_PII_KEYS_JSON", "{}"))
    if not isinstance(tenant_keys, dict) or not tenant_keys:
        raise RuntimeError("AZCALL_TENANT_KEYS_JSON is not configured")
    tenant_id, api_key = next(iter(tenant_keys.items()))
    pii_key = pii_keys.get(tenant_id) if isinstance(pii_keys, dict) else None
    if not isinstance(pii_key, str) or not pii_key:
        raise RuntimeError("AZCALL_TENANT_PII_KEYS_JSON is not configured for the tenant")
    return str(api_key), pii_key


def request_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 180.0,
) -> Json:
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        payload = error.read()
        try:
            detail = json.loads(payload.decode("utf-8")).get("detail")
        except Exception:
            detail = payload.decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"API {error.code}: {detail or error.reason}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"API connection failed: {error.reason}") from error
    result = json.loads(payload.decode("utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError("API returned an invalid JSON object")
    return result


def multipart_audio(path: Path, operator_name: str) -> tuple[bytes, str]:
    boundary = f"azcall-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    chunks: list[bytes] = []

    def field(name: str, value: str) -> None:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    field("operator_name", operator_name)
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; name="audio"; filename="{path.name}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode(),
            path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ProductionApi:
    def __init__(self, endpoint: str, api_key: str, pii_key: str) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.pii_key = pii_key

    def submit(self, path: Path, operator_name: str, idempotency_key: str) -> str:
        body, content_type = multipart_audio(path, operator_name)
        result = request_json(
            f"{self.endpoint}/v1/jobs",
            method="POST",
            headers={
                "Content-Type": content_type,
                "X-API-Key": self.api_key,
                "X-Idempotency-Key": idempotency_key,
            },
            body=body,
        )
        job_id = result.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise RuntimeError("API did not return a job id")
        return job_id

    def status(self, job_id: str) -> Json:
        return request_json(
            f"{self.endpoint}/v1/jobs/{urllib.parse.quote(job_id)}",
            headers={"X-API-Key": self.api_key},
            timeout=30,
        )

    def result(self, job_id: str) -> Json:
        return request_json(
            f"{self.endpoint}/v1/jobs/{urllib.parse.quote(job_id)}/result?include_pii=true",
            headers={"X-API-Key": self.api_key, "X-PII-API-Key": self.pii_key},
        )


def analysis_confidence_score(result: Json, quality: Json) -> float:
    direct = quality.get("score")
    if isinstance(direct, (int, float)):
        return round(max(0.0, min(1.0, float(direct))), 4)

    local_pass = result.get("ensemble", {}).get("local_selected_pass")
    attempts = [
        attempt
        for attempt in result.get("attempts", [])
        if isinstance(attempt, dict) and isinstance(attempt.get("quality_score"), (int, float))
    ]
    selected = next((attempt for attempt in attempts if attempt.get("name") == local_pass), None)
    if selected:
        return round(max(0.0, min(1.0, float(selected["quality_score"]))), 4)
    if attempts:
        return round(max(0.0, min(1.0, max(float(item["quality_score"]) for item in attempts))), 4)
    return 0.5


def public_words(segment: Json) -> list[Json]:
    words: list[Json] = []
    for word in segment.get("words", []):
        if not isinstance(word, dict) or not str(word.get("text", "")).strip():
            continue
        words.append(
            {
                "start": round(safe_float(word.get("start")), 3),
                "end": round(safe_float(word.get("end"), safe_float(word.get("start"))), 3),
                "text": str(word.get("text", "")).strip(),
                "probability": (
                    round(float(word["probability"]), 4)
                    if isinstance(word.get("probability"), (int, float))
                    else None
                ),
            }
        )
    return words


def build_call_entry(call_id: str, wav_file: Path, result: Json, job_id: str) -> Json:
    audio = result.get("audio", {}) if isinstance(result.get("audio"), dict) else {}
    diarization = result.get("diarization", {}) if isinstance(result.get("diarization"), dict) else {}
    transcript = result.get("transcript", {}) if isinstance(result.get("transcript"), dict) else {}
    quality = result.get("quality", {}) if isinstance(result.get("quality"), dict) else {}
    ensemble = result.get("ensemble", {}) if isinstance(result.get("ensemble"), dict) else {}
    metrics = quality.get("metrics", {}) if isinstance(quality.get("metrics"), dict) else {}
    findings = quality.get("findings", []) if isinstance(quality.get("findings"), list) else []
    raw_segments = transcript.get("segments", [])
    if not isinstance(raw_segments, list) or not raw_segments:
        raw_segments = transcript.get("dialogue_turns", [])

    segments: list[Json] = []
    for segment in raw_segments if isinstance(raw_segments, list) else []:
        if not isinstance(segment, dict) or not str(segment.get("text", "")).strip():
            continue
        role = str(segment.get("role", "unknown"))
        if role not in {"operator", "customer", "system", "unknown", "speaker_0", "speaker_1"}:
            role = "unknown"
        segments.append(
            {
                "start": round(safe_float(segment.get("start")), 3),
                "end": round(safe_float(segment.get("end"), safe_float(segment.get("start"))), 3),
                "role": role,
                "speaker": str(segment.get("speaker", "unknown")),
                "text": str(segment.get("text", "")).strip(),
                "words": public_words(segment),
            }
        )

    duration_sec = safe_float(audio.get("duration_sec"))
    overlap_sec = safe_float(diarization.get("overlap_duration_sec"))
    speech_duration = safe_float(
        transcript.get("speech_duration_sec"),
        safe_float(audio.get("vad_speech_sec"), duration_sec),
    )
    selection = ensemble.get("selection", {}) if isinstance(ensemble.get("selection"), dict) else {}
    critical_codes = [
        str(item.get("code"))
        for item in findings
        if isinstance(item, dict) and item.get("severity") == "critical" and item.get("code")
    ]
    warning_codes = [
        str(item.get("code"))
        for item in findings
        if isinstance(item, dict) and item.get("severity") == "warning" and item.get("code")
    ]

    return {
        "id": call_id,
        "filename": wav_file.name,
        "audio_url": f"/sounds_2/{wav_file.name}",
        "operator_name": get_operator_name(wav_file.name),
        "analysis_status": "ready",
        "duration_sec": round(duration_sec, 3),
        "speech_duration_sec": round(speech_duration, 3),
        "sample_rate_hz": safe_int(audio.get("sample_rate_hz"), 8000),
        "channels": safe_int(audio.get("channels"), 1),
        "level_separation_db": round(safe_float(audio.get("level_separation_db")), 2),
        "overlap_sec": round(overlap_sec, 3),
        "overlap_pct": round((overlap_sec / max(0.1, duration_sec)) * 100, 2),
        "selected_pass": str(result.get("selected_pass") or transcript.get("model") or "adaptive"),
        "selected_model": str(selection.get("primary_model") or transcript.get("model") or "adaptive"),
        "selected_quality": {
            "decision": str(quality.get("decision") or "review_required"),
            "score": analysis_confidence_score(result, quality),
            "score_basis": str(quality.get("score_basis") or "runtime_evidence"),
            "critical": critical_codes,
            "warnings": warning_codes,
            "metrics": {
                "word_count": safe_int(metrics.get("word_count")),
                "words_per_speech_second": round(safe_float(metrics.get("words_per_speech_second")), 3),
                "mean_word_probability": metrics.get("mean_word_probability"),
                "low_confidence_word_ratio": round(safe_float(metrics.get("low_confidence_word_ratio")), 4),
                "repetition": metrics.get("repetition", {"max_count": 0, "duplicate_ratio": 0.0}),
            },
        },
        "uncertainty_regions": metrics.get("uncertainty_regions", []),
        "transcript_segments": segments,
        "production_run": {
            "job_id": job_id,
            "pipeline_version": result.get("pipeline_version"),
            "ensemble_status": ensemble.get("status"),
            "elapsed_sec": safe_float(ensemble.get("elapsed_sec")),
            "reported_cost_usd": safe_float(ensemble.get("reported_cost")),
            "provider_failure_count": safe_int(ensemble.get("provider_failure_count")),
        },
    }


def write_benchmark(calls: list[Json], destination: Path) -> None:
    duration = sum(safe_float(call.get("duration_sec")) for call in calls)
    scores = [safe_float(call.get("selected_quality", {}).get("score")) for call in calls]
    costs = [safe_float(call.get("production_run", {}).get("reported_cost_usd")) for call in calls]
    decisions = [call.get("selected_quality", {}).get("decision") for call in calls]
    payload = {
        "dataset_name": "sounds_2 (18 production zəng analizi)",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "score_notice": "Per-call runtime evidence; not owner Gold accuracy.",
        "summary": {
            "call_count": len(calls),
            "total_calls": 18,
            "duration_sec": round(duration, 3),
            "selected_accepted": decisions.count("accepted"),
            "selected_review_required": decisions.count("review_required"),
            "selected_retry_unresolved": decisions.count("retry_required"),
            "average_score": round(sum(scores) / max(1, len(scores)), 4),
            "reported_cost_usd": round(sum(costs), 6),
        },
        "calls": sorted(calls, key=lambda item: str(item["id"])),
    }
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=Path("public/sounds_2"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/sounds_2_results"))
    parser.add_argument("--benchmark", type=Path, default=Path("public/data/sounds_2_benchmark.json"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--poll-seconds", type=float, default=1.5)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    parser.add_argument("--retries", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wav_files = sorted(args.audio_dir.resolve().glob("*.wav"))
    if len(wav_files) != 18:
        raise RuntimeError(f"Expected 18 WAV files, found {len(wav_files)} in {args.audio_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.benchmark.parent.mkdir(parents=True, exist_ok=True)

    env = load_env(args.env_file)
    api_key, pii_key = tenant_credentials(env)
    api = ProductionApi(args.endpoint, api_key, pii_key)
    health = request_json(f"{args.endpoint.rstrip('/')}/health", timeout=20)
    print(
        f"Production API ready: pipeline={health.get('pipeline_version', 'unknown')} "
        f"mode={health.get('processing_mode', 'unknown')}",
        flush=True,
    )

    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    jobs: dict[str, Json] = {}
    for index, wav_file in enumerate(wav_files, start=1):
        operator = get_operator_name(wav_file.name)
        idempotency = f"sounds2-{run_id}-{wav_file.stem}-r0"
        job_id = api.submit(wav_file, operator, idempotency)
        jobs[wav_file.stem] = {
            "file": wav_file,
            "job_id": job_id,
            "attempt": 0,
            "status": "queued",
        }
        print(f"[{index:02d}/18] queued {wav_file.stem} -> {job_id}", flush=True)

    deadline = time.monotonic() + args.timeout_seconds
    completed: dict[str, Json] = {}
    last_heartbeat = time.monotonic()
    while len(completed) < len(jobs):
        if time.monotonic() > deadline:
            pending = sorted(set(jobs) - set(completed))
            raise RuntimeError(f"Timed out with {len(pending)} calls pending: {', '.join(pending)}")

        for call_id, state in jobs.items():
            if call_id in completed:
                continue
            status = api.status(str(state["job_id"]))
            next_status = str(status.get("status", "unknown"))
            if next_status != state["status"]:
                state["status"] = next_status
                print(f"[{len(completed):02d}/18] {call_id}: {next_status}", flush=True)
            if next_status == "failed":
                if safe_int(state["attempt"]) < args.retries:
                    state["attempt"] = safe_int(state["attempt"]) + 1
                    retry_key = f"sounds2-{run_id}-{call_id}-r{state['attempt']}"
                    state["job_id"] = api.submit(
                        Path(state["file"]), get_operator_name(Path(state["file"]).name), retry_key
                    )
                    state["status"] = "queued"
                    print(f"  retry {state['attempt']} -> {state['job_id']}", flush=True)
                    continue
                raise RuntimeError(
                    f"{call_id} failed after {state['attempt']} retries: "
                    f"{status.get('error_code') or status.get('detail') or 'unknown error'}"
                )
            if next_status != "succeeded":
                continue

            result = api.result(str(state["job_id"]))
            raw_path = args.output_dir / f"{call_id}.json"
            raw_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            entry = build_call_entry(call_id, Path(state["file"]), result, str(state["job_id"]))
            completed[call_id] = entry
            # Publish only freshly completed calls during the rollout. The UI
            # polls this file, so stale analyses disappear immediately and the
            # final call naturally replaces the partial set with all 18.
            write_benchmark(list(completed.values()), args.benchmark)
            run = entry["production_run"]
            print(
                f"[{len(completed):02d}/18] done {call_id}: "
                f"score={entry['selected_quality']['score']:.1%} "
                f"cost=${run['reported_cost_usd']:.4f} elapsed={run['elapsed_sec']:.1f}s",
                flush=True,
            )

        now = time.monotonic()
        if now - last_heartbeat >= 15 and len(completed) < len(jobs):
            processing = sum(1 for state in jobs.values() if state["status"] == "processing")
            queued = sum(1 for state in jobs.values() if state["status"] == "queued")
            print(f"Progress: {len(completed)}/18 complete, {processing} processing, {queued} queued", flush=True)
            last_heartbeat = now
        if len(completed) < len(jobs):
            time.sleep(args.poll_seconds)

    calls = list(completed.values())
    write_benchmark(calls, args.benchmark)
    total_cost = sum(safe_float(call["production_run"]["reported_cost_usd"]) for call in calls)
    print(f"All 18 calls re-analyzed. Reported cloud cost: ${total_cost:.4f}", flush=True)
    print(f"Updated {args.benchmark}", flush=True)


if __name__ == "__main__":
    main()
