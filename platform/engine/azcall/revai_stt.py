from __future__ import annotations

import hashlib
import json
import math
import mimetypes
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import requests

from .audio import AudioInspector
from .quality import normalized_words
from .stt_benchmark import file_source_id, packet_audio


REVAI_API_BASE_URL = "https://api.rev.ai/speechtotext/v1"
DEFAULT_MODEL = "non-english-default"
DEFAULT_LANGUAGE = "az"
API_CONTRACT_REVISION = "rev-ai-async-openapi-2026-08-30"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_FILE_BYTES = 2_000_000_000
MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_TRANSCRIPT_WORD_LIMIT = 48
DEFAULT_DELETE_AFTER_SECONDS = 3600


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def configuration(*, diarize: bool = True) -> dict:
    return {
        "endpoint": f"{REVAI_API_BASE_URL}/jobs",
        "transcript_accept": "application/vnd.rev.transcript.v1.0+json",
        "language": DEFAULT_LANGUAGE,
        # Rev documents that transcriber selection is ignored for non-English jobs.
        "model_selection": "provider_non_english_default",
        "skip_diarization": not bool(diarize),
        "delete_after_seconds": DEFAULT_DELETE_AFTER_SECONDS,
        "api_contract_revision": API_CONTRACT_REVISION,
    }


def configuration_digest(value: dict) -> str:
    rendered = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]


def _error_detail(response: object, access_token: str) -> str:
    try:
        payload = response.json()
    except (AttributeError, ValueError):
        return "provider_error"
    if not isinstance(payload, dict):
        return "provider_error"
    value = (
        payload.get("detail")
        or payload.get("title")
        or payload.get("message")
        or payload.get("error")
        or "provider_error"
    )
    detail = str(value).replace("\n", " ")[:500]
    return detail.replace(access_token, "[redacted]") if access_token else detail


def _require_json(
    response: object, expected_statuses: set[int], *, access_token: str
) -> dict:
    status_code = int(getattr(response, "status_code", 0))
    if status_code not in expected_statuses:
        raise RuntimeError(
            f"Rev AI HTTP {status_code}: {_error_detail(response, access_token)}"
        )
    try:
        payload = response.json()
    except (AttributeError, ValueError) as error:
        raise ValueError("Rev AI response is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("Rev AI response must be a JSON object")
    return payload


def _request_with_retries(
    request: Callable[[], object],
    *,
    expected_statuses: set[int],
    access_token: str,
    max_attempts: int,
    retry_delay_sec: float,
) -> tuple[dict, int]:
    for attempt in range(1, max_attempts + 1):
        try:
            response = request()
        except (requests.ConnectionError, requests.Timeout):
            if attempt >= max_attempts:
                raise
            if retry_delay_sec:
                time.sleep(retry_delay_sec * attempt)
            continue
        status_code = int(getattr(response, "status_code", 0))
        if status_code in expected_statuses:
            return (
                _require_json(
                    response, expected_statuses, access_token=access_token
                ),
                attempt,
            )
        if status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
            if retry_delay_sec:
                time.sleep(retry_delay_sec * attempt)
            continue
        return (
            _require_json(response, expected_statuses, access_token=access_token),
            attempt,
        )
    raise RuntimeError("Rev AI retry loop exhausted")


def _validate_job(payload: object, *, source_id: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Rev AI job must be a JSON object")
    if not str(payload.get("id") or "").strip():
        raise ValueError("Rev AI job has no id")
    if payload.get("type") != "async":
        raise ValueError("Rev AI returned a non-async job")
    if payload.get("metadata") != source_id:
        raise ValueError("Rev AI job metadata does not match the source id")
    if str(payload.get("language") or "").lower() != DEFAULT_LANGUAGE:
        raise ValueError("Rev AI job language is not Azerbaijani")
    status = str(payload.get("status") or "")
    if status not in {"in_progress", "transcribed", "failed"}:
        raise ValueError(f"Unknown Rev AI job status: {status or 'missing'}")
    return payload


def _speaker_label(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "unknown"
    if value < 0 or value > 10_000:
        return "unknown"
    return f"speaker_{value}"


def _validate_transcript(payload: object, *, diarize: bool) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Rev AI transcript must be a JSON object")
    monologues = payload.get("monologues")
    if not isinstance(monologues, list):
        raise ValueError("Rev AI transcript has no monologues array")
    for monologue_index, monologue in enumerate(monologues):
        if not isinstance(monologue, dict):
            raise ValueError(
                f"Rev AI monologue {monologue_index} must be an object"
            )
        if diarize and _speaker_label(monologue.get("speaker")) == "unknown":
            raise ValueError(
                f"Rev AI monologue {monologue_index} has no valid speaker"
            )
        elements = monologue.get("elements")
        if not isinstance(elements, list):
            raise ValueError(
                f"Rev AI monologue {monologue_index} has no elements array"
            )
        previous_word_start = -1.0
        for element_index, element in enumerate(elements):
            if not isinstance(element, dict):
                raise ValueError(
                    f"Rev AI monologue {monologue_index} element "
                    f"{element_index} is invalid"
                )
            element_type = element.get("type")
            value = element.get("value")
            if element_type not in {"text", "punct", "unknown"} or not isinstance(
                value, str
            ):
                raise ValueError(
                    f"Rev AI monologue {monologue_index} element "
                    f"{element_index} has invalid type/value"
                )
            if element_type != "text":
                continue
            try:
                start = float(element["ts"])
                end = float(element["end_ts"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Rev AI monologue {monologue_index} word "
                    f"{element_index} has invalid timing"
                ) from error
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end < start
                or start < previous_word_start
            ):
                raise ValueError(
                    f"Rev AI monologue {monologue_index} word "
                    f"{element_index} timing is invalid"
                )
            previous_word_start = start
            confidence = element.get("confidence")
            if confidence is not None:
                if isinstance(confidence, bool) or not isinstance(
                    confidence, (int, float)
                ):
                    raise ValueError("Rev AI word confidence is invalid")
                if not math.isfinite(float(confidence)) or not 0 <= float(
                    confidence
                ) <= 1:
                    raise ValueError("Rev AI word confidence is invalid")
    return payload


def transcribe(
    *,
    audio_path: str | Path,
    access_token: str,
    diarize: bool = True,
    timeout_sec: float = 900.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
    session: requests.Session | None = None,
) -> tuple[dict, dict, float, int]:
    audio = Path(audio_path).resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    if not access_token.strip():
        raise ValueError("Rev AI access token is required")
    file_size = audio.stat().st_size
    if file_size <= 0 or file_size >= MAX_FILE_BYTES:
        raise ValueError("Rev AI audio must be non-empty and smaller than 2 GB")
    if (
        timeout_sec <= 0
        or poll_interval_sec < 0
        or max_attempts <= 0
        or retry_delay_sec < 0
    ):
        raise ValueError("Rev AI timeout/attempt settings are invalid")

    source_id = file_source_id(audio)
    config = configuration(diarize=diarize)
    options = {
        "metadata": source_id,
        "language": DEFAULT_LANGUAGE,
        "skip_diarization": config["skip_diarization"],
        "delete_after_seconds": config["delete_after_seconds"],
    }
    client = session or requests.Session()
    owns_client = session is None
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "User-Agent": "AzCall/0.5",
    }
    started = time.monotonic()
    request_count = 0
    job_id: str | None = None
    request_timeout = min(max(timeout_sec, 1.0), 120.0)
    try:

        def create_request() -> object:
            content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
            with audio.open("rb") as handle:
                return client.post(
                    f"{REVAI_API_BASE_URL}/jobs",
                    headers=headers,
                    files={
                        "media": (audio.name, handle, content_type),
                        "options": (
                            None,
                            json.dumps(options, ensure_ascii=False),
                            "application/json",
                        ),
                    },
                    timeout=request_timeout,
                )

        created, attempts = _request_with_retries(
            create_request,
            expected_statuses={200, 201},
            access_token=access_token,
            # The asynchronous create endpoint has no documented idempotency key.
            max_attempts=1,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        created = _validate_job(created, source_id=source_id)
        job_id = str(created["id"])

        deadline = started + timeout_sec
        completed_job = created
        while completed_job["status"] != "transcribed":
            if completed_job["status"] == "failed":
                detail = str(
                    completed_job.get("failure_detail")
                    or completed_job.get("failure")
                    or "provider_error"
                )[:500]
                raise RuntimeError(
                    "Rev AI transcription failed: "
                    + detail.replace(access_token, "[redacted]")
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Rev AI transcription timed out")
            if poll_interval_sec:
                time.sleep(poll_interval_sec)
            completed_job, attempts = _request_with_retries(
                lambda: client.get(
                    f"{REVAI_API_BASE_URL}/jobs/{job_id}",
                    headers=headers,
                    timeout=request_timeout,
                ),
                expected_statuses={200},
                access_token=access_token,
                max_attempts=max_attempts,
                retry_delay_sec=retry_delay_sec,
            )
            request_count += attempts
            completed_job = _validate_job(completed_job, source_id=source_id)

        transcript, attempts = _request_with_retries(
            lambda: client.get(
                f"{REVAI_API_BASE_URL}/jobs/{job_id}/transcript",
                headers={
                    **headers,
                    "Accept": config["transcript_accept"],
                },
                timeout=request_timeout,
            ),
            expected_statuses={200},
            access_token=access_token,
            max_attempts=max_attempts,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        return (
            _validate_transcript(transcript, diarize=diarize),
            completed_job,
            time.monotonic() - started,
            request_count,
        )
    finally:
        if cleanup and job_id:
            try:
                client.delete(
                    f"{REVAI_API_BASE_URL}/jobs/{job_id}",
                    headers=headers,
                    timeout=request_timeout,
                )
            except requests.RequestException:
                pass
        if owns_client:
            client.close()


def normalize_response(
    *,
    transcript: dict,
    job: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    request_count: int,
    diarize: bool = True,
) -> dict:
    audio = Path(audio_path).resolve()
    source_id = file_source_id(audio)
    payload = _validate_transcript(transcript, diarize=diarize)
    job_payload = _validate_job(job, source_id=source_id)
    if job_payload["status"] != "transcribed":
        raise ValueError("Rev AI job is not transcribed")
    profile = AudioInspector().inspect(audio)
    config = configuration(diarize=diarize)
    segments: list[dict] = []
    speakers: set[str] = set()
    word_timestamps_returned = False
    for monologue in payload["monologues"]:
        elements = monologue["elements"]
        text = "".join(str(element["value"]) for element in elements).strip()
        word_elements = [element for element in elements if element["type"] == "text"]
        if not text or not word_elements:
            continue
        speaker = _speaker_label(monologue.get("speaker")) if diarize else "unknown"
        if speaker != "unknown":
            speakers.add(speaker)
        words: list[dict] = []
        for element in word_elements:
            rendered = str(element["value"]).strip()
            if not rendered:
                continue
            confidence = element.get("confidence")
            probability = float(confidence) if confidence is not None else None
            words.append(
                {
                    "text": rendered,
                    "normalized": " ".join(normalized_words(rendered)),
                    "start": round(float(element["ts"]), 3),
                    "end": round(float(element["end_ts"]), 3),
                    "speaker": speaker,
                    "role": "unknown",
                    "overlap": False,
                    "probability": probability,
                    "probability_source": (
                        "rev_ai_native_word_confidence"
                        if probability is not None
                        else None
                    ),
                }
            )
        word_timestamps_returned = word_timestamps_returned or bool(words)
        segments.append(
            {
                "start": round(float(word_elements[0]["ts"]), 3),
                "end": round(float(word_elements[-1]["end_ts"]), 3),
                "text": text,
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "words": words,
                "provider_confidence": None,
            }
        )

    text = " ".join(segment["text"] for segment in segments).strip()
    duration = float(profile.duration_sec)
    word_count = len(normalized_words(text))
    maximum_words = max(
        MIN_TRANSCRIPT_WORD_LIMIT,
        math.ceil(duration * MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND),
    )
    if word_count > maximum_words:
        raise ValueError(
            "Rev AI transcript density exceeded the fail-closed limit: "
            f"{word_count} words for {duration:.3f}s audio; maximum {maximum_words}"
        )
    speaker_evidence = bool(diarize and speakers)
    provider_duration = job_payload.get("duration_seconds")
    if isinstance(provider_duration, bool) or not isinstance(
        provider_duration, (int, float)
    ):
        provider_duration = None
    digest = configuration_digest(config)
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "status": "completed",
        "source_id": source_id,
        "provider": "rev_ai",
        "model": DEFAULT_MODEL,
        "model_family": "rev-ai-non-english",
        "configuration": config,
        "configuration_digest": digest,
        "audio": asdict(profile),
        "transcript": {
            "name": "rev-ai-azerbaijani-async",
            "model": DEFAULT_MODEL,
            "language": DEFAULT_LANGUAGE,
            "audio_duration_sec": duration,
            "provider_duration_sec": (
                round(float(provider_duration), 3)
                if provider_duration is not None
                else None
            ),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "text": text,
            "segments": segments,
        },
        "diarization": {
            "sample_rate_hz": profile.sample_rate_hz,
            "turns": [
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "speaker": segment["speaker"],
                }
                for segment in segments
                if segment["speaker"] != "unknown" and segment["end"] > segment["start"]
            ],
            "overlap_intervals": [],
            "overlap_evidence_returned": False,
            "strategy": "rev_ai_native_monologue_diarization",
        },
        "role_mapping": {},
        "role_identity": {
            "source": "provider_speaker_diarization_unmapped",
            "verified": False,
            "provider_native_labels_returned": False,
            "requires_role_mapping": True,
            "requires_human_gold": True,
        },
        "capabilities": {
            "utterance_timestamps_returned": bool(segments),
            "word_timestamps_returned": word_timestamps_returned,
            "speaker_labels_returned": speaker_evidence,
            "native_roles_returned": False,
            "overlap_evidence_returned": False,
        },
        "evaluation_capabilities": {
            "source": "rev_ai_native_monologue_and_word_timing",
            "text": True,
            "segment_roles": False,
            "time_alignment": bool(segments),
            "diarization": speaker_evidence,
            "word_timestamps": word_timestamps_returned,
        },
        "transport_audit": {
            "request_count": int(request_count),
            "api_contract_revision": API_CONTRACT_REVISION,
            "provider_cleanup_requested": True,
        },
        "health_gate": {
            "status": "passed",
            "word_count": word_count,
            "maximum_word_count": maximum_words,
        },
        "summary": {
            "status": "completed",
            "word_count": word_count,
            "speaker_ids": sorted(speakers),
            "detected_languages": [DEFAULT_LANGUAGE],
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "accuracy_status": "awaiting_human_reference",
        },
        "production_eligible": False,
    }


def run(
    *,
    audio_path: str | Path,
    output_path: str | Path,
    access_token: str,
    diarize: bool = True,
    timeout_sec: float = 900.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
) -> dict:
    transcript, job, elapsed, request_count = transcribe(
        audio_path=audio_path,
        access_token=access_token,
        diarize=diarize,
        timeout_sec=timeout_sec,
        poll_interval_sec=poll_interval_sec,
        max_attempts=max_attempts,
        retry_delay_sec=retry_delay_sec,
        cleanup=cleanup,
    )
    result = normalize_response(
        transcript=transcript,
        job=job,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        request_count=request_count,
        diarize=diarize,
    )
    result["transport_audit"]["provider_cleanup_requested"] = bool(cleanup)
    _write_json(Path(output_path).resolve(), result)
    return result


def _cached_result(
    path: Path, *, source_id: str, expected_configuration_digest: str
) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid Rev AI cache file: {path.name}") from error
    if result.get("source_id") != source_id:
        raise ValueError(f"Cached Rev AI source mismatch: {path.name}")
    if result.get("provider") != "rev_ai" or result.get("model") != DEFAULT_MODEL:
        raise ValueError(f"Cached Rev AI provider/model mismatch: {path.name}")
    if result.get("configuration_digest") != expected_configuration_digest:
        raise ValueError(f"Cached Rev AI configuration mismatch: {path.name}")
    if result.get("status") != "completed":
        raise ValueError(f"Cached Rev AI result is incomplete: {path.name}")
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    access_token: str,
    diarize: bool = True,
    timeout_sec: float = 900.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
    call_ids: set[str] | None = None,
    force: bool = False,
    transcriber: Callable[..., dict] = run,
) -> dict:
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if not tasks:
        raise ValueError("No Rev AI packet tasks were selected")
    for task in tasks:
        if file_source_id(task["audio_path"]) != task["source_id"]:
            raise ValueError(f"Packet source_id mismatch for {task['call_id']}")

    config = configuration(diarize=diarize)
    digest = configuration_digest(config)
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    failures: list[dict] = []
    cache_hit_count = 0
    for index, task in enumerate(tasks, start=1):
        result_path = destination / f"{task['call_id']}.json"
        result = None
        if not force:
            result = _cached_result(
                result_path,
                source_id=task["source_id"],
                expected_configuration_digest=digest,
            )
        if result is None:
            try:
                result = transcriber(
                    audio_path=task["audio_path"],
                    output_path=result_path,
                    access_token=access_token,
                    diarize=diarize,
                    timeout_sec=timeout_sec,
                    poll_interval_sec=poll_interval_sec,
                    max_attempts=max_attempts,
                    retry_delay_sec=retry_delay_sec,
                    cleanup=cleanup,
                )
            except Exception as error:
                failures.append(
                    {
                        "call_id": task["call_id"],
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:500],
                    }
                )
                continue
        else:
            cache_hit_count += 1
        row = {"call_id": task["call_id"], **result["summary"]}
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] Rev AI {task['call_id']}: "
            f"words={row['word_count']} speakers={len(row['speaker_ids'])}",
            flush=True,
        )

    completed_call_ids = {row["call_id"] for row in rows}
    summary = {
        "schema_version": 1,
        "provider": "rev_ai",
        "model": DEFAULT_MODEL,
        "configuration": config,
        "configuration_digest": digest,
        "expected_call_count": len(tasks),
        "completed_call_count": len(rows),
        "cache_hit_count": cache_hit_count,
        "failure_count": len(failures),
        "operationally_complete": len(rows) == len(tasks) and not failures,
        "completed_call_ids": sorted(completed_call_ids),
        "missing_call_ids": sorted(
            {task["call_id"] for task in tasks} - completed_call_ids
        ),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "calls": rows,
        "failures": sorted(failures, key=lambda row: row["call_id"]),
        "accuracy_status": "awaiting_adjudicated_gold",
        "production_eligible": False,
    }
    _write_json(destination / "summary.json", summary)
    return summary
