from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import requests

from .audio import AudioInspector
from .quality import normalized_words
from .stt_benchmark import file_source_id, packet_audio


ASSEMBLYAI_API_BASE_URL = "https://api.assemblyai.com/v2"
DEFAULT_MODEL = "universal-2"
DEFAULT_LANGUAGE = "az"
API_CONTRACT_REVISION = "assemblyai-docs-2026-08-30"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_FILE_BYTES = 2_200_000_000
MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_TRANSCRIPT_WORD_LIMIT = 48
SPEAKER_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def configuration(*, diarize: bool = True, speakers_expected: int = 2) -> dict:
    if isinstance(speakers_expected, bool) or not isinstance(speakers_expected, int):
        raise ValueError("AssemblyAI speakers_expected must be an integer")
    if speakers_expected < 1 or speakers_expected > 10:
        raise ValueError("AssemblyAI speakers_expected must be between 1 and 10")
    return {
        "endpoint": f"{ASSEMBLYAI_API_BASE_URL}/transcript",
        "upload_endpoint": f"{ASSEMBLYAI_API_BASE_URL}/upload",
        "speech_models": [DEFAULT_MODEL],
        "language_code": DEFAULT_LANGUAGE,
        "speaker_labels": bool(diarize),
        "speakers_expected": int(speakers_expected),
        "punctuate": True,
        "format_text": True,
        "api_contract_revision": API_CONTRACT_REVISION,
    }


def configuration_digest(value: dict) -> str:
    rendered = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]


def _error_detail(response: object, api_key: str) -> str:
    try:
        payload = response.json()
    except (AttributeError, ValueError):
        return "provider_error"
    if not isinstance(payload, dict):
        return "provider_error"
    value = payload.get("error") or payload.get("message") or "provider_error"
    detail = str(value).replace("\n", " ")[:500]
    return detail.replace(api_key, "[redacted]") if api_key else detail


def _require_json(
    response: object, expected_statuses: set[int], *, api_key: str
) -> dict:
    status_code = int(getattr(response, "status_code", 0))
    if status_code not in expected_statuses:
        raise RuntimeError(
            f"AssemblyAI HTTP {status_code}: {_error_detail(response, api_key)}"
        )
    try:
        payload = response.json()
    except (AttributeError, ValueError) as error:
        raise ValueError("AssemblyAI response is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("AssemblyAI response must be a JSON object")
    return payload


def _request_with_retries(
    request: Callable[[], object],
    *,
    expected_statuses: set[int],
    api_key: str,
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
            return _require_json(response, expected_statuses, api_key=api_key), attempt
        if status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
            if retry_delay_sec:
                time.sleep(retry_delay_sec * attempt)
            continue
        return _require_json(response, expected_statuses, api_key=api_key), attempt
    raise RuntimeError("AssemblyAI retry loop exhausted")


def _validate_completed_payload(payload: object, *, diarize: bool) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("AssemblyAI result must be a JSON object")
    if payload.get("status") != "completed":
        raise ValueError("AssemblyAI result is not completed")
    if not isinstance(payload.get("text"), str):
        raise ValueError("AssemblyAI result has no transcript text")
    if payload.get("speech_model_used") != DEFAULT_MODEL:
        raise ValueError("AssemblyAI used a model other than pinned Universal-2")
    if str(payload.get("language_code") or "").lower() != DEFAULT_LANGUAGE:
        raise ValueError("AssemblyAI result language is not Azerbaijani")
    utterances = payload.get("utterances")
    if diarize and not isinstance(utterances, list):
        raise ValueError("AssemblyAI diarized result has no utterances array")
    if not diarize:
        utterances = utterances if isinstance(utterances, list) else []

    previous_start = -1.0
    rendered_text: list[str] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise ValueError(f"AssemblyAI utterance {index} must be an object")
        text = utterance.get("text")
        words = utterance.get("words")
        if not isinstance(text, str) or not isinstance(words, list):
            raise ValueError(f"AssemblyAI utterance {index} has invalid text/words")
        try:
            start_ms = float(utterance["start"])
            end_ms = float(utterance["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"AssemblyAI utterance {index} has invalid timing"
            ) from error
        if (
            not math.isfinite(start_ms)
            or not math.isfinite(end_ms)
            or start_ms < 0
            or end_ms < start_ms
            or start_ms < previous_start
        ):
            raise ValueError(f"AssemblyAI utterance {index} timing is invalid")
        previous_start = start_ms
        previous_word_start = -1.0
        for word_index, word in enumerate(words):
            if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                raise ValueError(
                    f"AssemblyAI utterance {index} word {word_index} is invalid"
                )
            try:
                word_start = float(word["start"])
                word_end = float(word["end"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"AssemblyAI utterance {index} word {word_index} has invalid timing"
                ) from error
            if (
                not math.isfinite(word_start)
                or not math.isfinite(word_end)
                or word_start < 0
                or word_end < word_start
                or word_start < previous_word_start
            ):
                raise ValueError(
                    f"AssemblyAI utterance {index} word {word_index} timing is invalid"
                )
            previous_word_start = word_start
        if text.strip():
            rendered_text.append(text.strip())
    if utterances and normalized_words(payload["text"]) != normalized_words(
        " ".join(rendered_text)
    ):
        raise ValueError("AssemblyAI full transcript and utterances disagree")
    return payload


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    diarize: bool = True,
    speakers_expected: int = 2,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
    session: requests.Session | None = None,
) -> tuple[dict, float, int]:
    audio = Path(audio_path).resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    if not api_key.strip():
        raise ValueError("AssemblyAI API key is required")
    file_size = audio.stat().st_size
    if file_size <= 0 or file_size > MAX_FILE_BYTES:
        raise ValueError("AssemblyAI audio must be non-empty and at most 2.2 GB")
    if (
        timeout_sec <= 0
        or poll_interval_sec < 0
        or max_attempts <= 0
        or retry_delay_sec < 0
    ):
        raise ValueError("AssemblyAI timeout/attempt settings are invalid")
    config = configuration(
        diarize=diarize, speakers_expected=speakers_expected
    )

    client = session or requests.Session()
    owns_client = session is None
    headers = {
        "Authorization": api_key,
        "Accept": "application/json",
        "User-Agent": "AzCall/0.5",
    }
    started = time.monotonic()
    request_count = 0
    transcript_id: str | None = None
    request_timeout = min(max(timeout_sec, 1.0), 120.0)
    try:

        def upload_request() -> object:
            with audio.open("rb") as handle:
                return client.post(
                    f"{ASSEMBLYAI_API_BASE_URL}/upload",
                    headers={**headers, "Content-Type": "application/octet-stream"},
                    data=handle,
                    timeout=request_timeout,
                )

        uploaded, attempts = _request_with_retries(
            upload_request,
            expected_statuses={200, 201},
            api_key=api_key,
            max_attempts=max_attempts,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        upload_url = str(uploaded.get("upload_url") or "")
        if not upload_url.startswith("https://"):
            raise ValueError("AssemblyAI upload response has no HTTPS upload_url")

        request_payload = {
            "audio_url": upload_url,
            "speech_models": config["speech_models"],
            "language_code": config["language_code"],
            "speaker_labels": config["speaker_labels"],
            "punctuate": config["punctuate"],
            "format_text": config["format_text"],
        }
        if diarize:
            request_payload["speakers_expected"] = config["speakers_expected"]
        created, attempts = _request_with_retries(
            lambda: client.post(
                f"{ASSEMBLYAI_API_BASE_URL}/transcript",
                headers={**headers, "Content-Type": "application/json"},
                json=request_payload,
                timeout=request_timeout,
            ),
            expected_statuses={200, 201},
            api_key=api_key,
            # This asynchronous create has no documented idempotency key.
            max_attempts=1,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        transcript_id = str(created.get("id") or "")
        if not transcript_id:
            raise ValueError("AssemblyAI create response has no transcript id")

        deadline = started + timeout_sec
        while True:
            status, attempts = _request_with_retries(
                lambda: client.get(
                    f"{ASSEMBLYAI_API_BASE_URL}/transcript/{transcript_id}",
                    headers=headers,
                    timeout=request_timeout,
                ),
                expected_statuses={200},
                api_key=api_key,
                max_attempts=max_attempts,
                retry_delay_sec=retry_delay_sec,
            )
            request_count += attempts
            state = str(status.get("status") or "")
            if state == "completed":
                return (
                    _validate_completed_payload(status, diarize=diarize),
                    time.monotonic() - started,
                    request_count,
                )
            if state == "error":
                detail = str(status.get("error") or "provider_error")[:500]
                raise RuntimeError(
                    "AssemblyAI transcription failed: "
                    + detail.replace(api_key, "[redacted]")
                )
            if state not in {"queued", "processing"}:
                raise ValueError(
                    f"Unknown AssemblyAI transcription status: {state or 'missing'}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("AssemblyAI transcription timed out")
            if poll_interval_sec:
                time.sleep(poll_interval_sec)
    finally:
        if cleanup and transcript_id:
            try:
                client.delete(
                    f"{ASSEMBLYAI_API_BASE_URL}/transcript/{transcript_id}",
                    headers=headers,
                    timeout=request_timeout,
                )
            except requests.RequestException:
                pass
        if owns_client:
            client.close()


def _speaker_label(value: object) -> str:
    rendered = str(value or "").strip()
    return f"speaker_{rendered}" if SPEAKER_PATTERN.fullmatch(rendered) else "unknown"


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    request_count: int,
    diarize: bool = True,
    speakers_expected: int = 2,
) -> dict:
    payload = _validate_completed_payload(response, diarize=diarize)
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    config = configuration(
        diarize=diarize, speakers_expected=speakers_expected
    )
    utterances = payload.get("utterances") or []
    segments: list[dict] = []
    speakers: set[str] = set()
    word_timestamps_returned = False
    for utterance in utterances:
        text = str(utterance["text"]).strip()
        if not text:
            continue
        speaker = _speaker_label(utterance.get("speaker")) if diarize else "unknown"
        if speaker != "unknown":
            speakers.add(speaker)
        words: list[dict] = []
        for raw_word in utterance["words"]:
            rendered = str(raw_word["text"]).strip()
            if not rendered:
                continue
            confidence = raw_word.get("confidence")
            try:
                probability = float(confidence) if confidence is not None else None
            except (TypeError, ValueError):
                probability = None
            word_speaker = (
                _speaker_label(raw_word.get("speaker")) if diarize else "unknown"
            )
            if word_speaker == "unknown":
                word_speaker = speaker
            words.append(
                {
                    "text": rendered,
                    "normalized": " ".join(normalized_words(rendered)),
                    "start": round(float(raw_word["start"]) / 1000.0, 3),
                    "end": round(float(raw_word["end"]) / 1000.0, 3),
                    "speaker": word_speaker,
                    "role": "unknown",
                    "overlap": False,
                    "probability": probability,
                    "probability_source": (
                        "assemblyai_native_word_confidence"
                        if probability is not None
                        else None
                    ),
                }
            )
        word_timestamps_returned = word_timestamps_returned or bool(words)
        segments.append(
            {
                "start": round(float(utterance["start"]) / 1000.0, 3),
                "end": round(float(utterance["end"]) / 1000.0, 3),
                "text": text,
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "words": words,
                "provider_confidence": utterance.get("confidence"),
            }
        )

    duration = float(profile.duration_sec)
    text = str(payload["text"]).strip()
    word_count = len(normalized_words(text))
    maximum_words = max(
        MIN_TRANSCRIPT_WORD_LIMIT,
        math.ceil(duration * MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND),
    )
    if word_count > maximum_words:
        raise ValueError(
            "AssemblyAI transcript density exceeded the fail-closed limit: "
            f"{word_count} words for {duration:.3f}s audio; maximum {maximum_words}"
        )
    speaker_evidence = bool(diarize and speakers)
    provider_duration = payload.get("audio_duration")
    if isinstance(provider_duration, bool) or not isinstance(
        provider_duration, (int, float)
    ):
        provider_duration = None
    digest = configuration_digest(config)
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "status": "completed",
        "source_id": file_source_id(audio),
        "provider": "assemblyai",
        "model": DEFAULT_MODEL,
        "model_family": "assemblyai-universal",
        "configuration": config,
        "configuration_digest": digest,
        "audio": asdict(profile),
        "transcript": {
            "name": "assemblyai-universal-2",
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
            "strategy": "assemblyai_universal2_native_utterance_diarization",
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
            "source": "assemblyai_native_utterance_and_word_timing",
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
    api_key: str,
    diarize: bool = True,
    speakers_expected: int = 2,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
) -> dict:
    response, elapsed, request_count = transcribe(
        audio_path=audio_path,
        api_key=api_key,
        diarize=diarize,
        speakers_expected=speakers_expected,
        timeout_sec=timeout_sec,
        poll_interval_sec=poll_interval_sec,
        max_attempts=max_attempts,
        retry_delay_sec=retry_delay_sec,
        cleanup=cleanup,
    )
    result = normalize_response(
        response=response,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        request_count=request_count,
        diarize=diarize,
        speakers_expected=speakers_expected,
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
        raise ValueError(f"Invalid AssemblyAI cache file: {path.name}") from error
    if result.get("source_id") != source_id:
        raise ValueError(f"Cached AssemblyAI source mismatch: {path.name}")
    if result.get("provider") != "assemblyai" or result.get("model") != DEFAULT_MODEL:
        raise ValueError(f"Cached AssemblyAI provider/model mismatch: {path.name}")
    if result.get("configuration_digest") != expected_configuration_digest:
        raise ValueError(f"Cached AssemblyAI configuration mismatch: {path.name}")
    if result.get("status") != "completed":
        raise ValueError(f"Cached AssemblyAI result is incomplete: {path.name}")
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    diarize: bool = True,
    speakers_expected: int = 2,
    timeout_sec: float = 600.0,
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
        raise ValueError("No AssemblyAI packet tasks were selected")
    for task in tasks:
        if file_source_id(task["audio_path"]) != task["source_id"]:
            raise ValueError(f"Packet source_id mismatch for {task['call_id']}")

    config = configuration(
        diarize=diarize, speakers_expected=speakers_expected
    )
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
                    api_key=api_key,
                    diarize=diarize,
                    speakers_expected=speakers_expected,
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
            f"[{index}/{len(tasks)}] AssemblyAI {task['call_id']}: "
            f"words={row['word_count']} speakers={len(row['speaker_ids'])}",
            flush=True,
        )

    completed_call_ids = {row["call_id"] for row in rows}
    summary = {
        "schema_version": 1,
        "provider": "assemblyai",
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
