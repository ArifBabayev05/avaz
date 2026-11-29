from __future__ import annotations

import hashlib
import json
import math
import mimetypes
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

import requests

from .audio import AudioInspector
from .quality import normalized_words
from .stt_benchmark import file_source_id, packet_audio


GLADIA_API_BASE_URL = "https://api.gladia.io/v2"
DEFAULT_MODEL = "solaria-1"
API_CONTRACT_REVISION = "gladia-v2-docs-2026-08-30"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_TRANSCRIPT_WORD_LIMIT = 48


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _normalize_languages(
    languages: Iterable[str] | None, *, code_switching: bool
) -> list[str]:
    rendered: list[str] = []
    seen: set[str] = set()
    for raw in languages or ():
        value = str(raw).strip().lower()
        if not value:
            raise ValueError("Gladia language codes cannot be blank")
        if len(value) not in {2, 3} or not value.isalpha():
            raise ValueError("Gladia languages must use ISO 639 codes")
        if value not in seen:
            rendered.append(value)
            seen.add(value)
    if not code_switching and len(rendered) > 1:
        raise ValueError("Gladia needs code_switching for multiple languages")
    return rendered


def configuration(
    *,
    languages: Iterable[str] | None = ("az",),
    code_switching: bool = False,
    diarize: bool = True,
    min_speakers: int = 1,
    max_speakers: int = 2,
) -> dict:
    normalized_languages = _normalize_languages(
        languages, code_switching=code_switching
    )
    if isinstance(min_speakers, bool) or isinstance(max_speakers, bool):
        raise ValueError("Gladia speaker bounds must be integers")
    if min_speakers < 1 or max_speakers < min_speakers:
        raise ValueError("Gladia speaker bounds are invalid")
    return {
        "endpoint": f"{GLADIA_API_BASE_URL}/pre-recorded",
        "upload_endpoint": f"{GLADIA_API_BASE_URL}/upload",
        "model": DEFAULT_MODEL,
        "api_contract_revision": API_CONTRACT_REVISION,
        "languages": normalized_languages,
        "code_switching": bool(code_switching),
        "diarization": bool(diarize),
        "min_speakers": int(min_speakers),
        "max_speakers": int(max_speakers),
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
    detail = str(
        payload.get("message")
        or payload.get("error")
        or payload.get("detail")
        or "provider_error"
    )
    rendered = detail.replace("\n", " ")[:500]
    return rendered.replace(api_key, "[redacted]") if api_key else rendered


def _require_json(
    response: object, expected_statuses: set[int], *, api_key: str
) -> dict:
    status_code = int(getattr(response, "status_code", 0))
    if status_code not in expected_statuses:
        raise RuntimeError(
            f"Gladia HTTP {status_code}: {_error_detail(response, api_key)}"
        )
    try:
        payload = response.json()
    except (AttributeError, ValueError) as error:
        raise ValueError("Gladia response is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("Gladia response must be a JSON object")
    return payload


def _validate_completed_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Gladia result must be a JSON object")
    if payload.get("status") != "done":
        raise ValueError("Gladia result is not completed")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("Gladia result has no result object")
    transcription = result.get("transcription")
    if not isinstance(transcription, dict):
        raise ValueError("Gladia result has no transcription object")
    if not isinstance(transcription.get("full_transcript"), str):
        raise ValueError("Gladia transcription has no full_transcript")
    utterances = transcription.get("utterances")
    if not isinstance(utterances, list):
        raise ValueError("Gladia transcription has no utterances array")

    previous_start = -1.0
    rendered_text: list[str] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise ValueError(f"Gladia utterance {index} must be an object")
        text = utterance.get("text")
        words = utterance.get("words")
        if not isinstance(text, str) or not isinstance(words, list):
            raise ValueError(f"Gladia utterance {index} has invalid text/words")
        try:
            start = float(utterance["start"])
            end = float(utterance["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Gladia utterance {index} has invalid timing") from error
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError(f"Gladia utterance {index} timing is invalid")
        if start < previous_start:
            raise ValueError("Gladia utterances are not ordered by start time")
        previous_start = start
        previous_word_start = -1.0
        for word_index, word in enumerate(words):
            if not isinstance(word, dict) or not isinstance(word.get("word"), str):
                raise ValueError(
                    f"Gladia utterance {index} word {word_index} is invalid"
                )
            try:
                word_start = float(word["start"])
                word_end = float(word["end"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Gladia utterance {index} word {word_index} has invalid timing"
                ) from error
            if (
                not math.isfinite(word_start)
                or not math.isfinite(word_end)
                or word_start < 0
                or word_end < word_start
                or word_start < previous_word_start
            ):
                raise ValueError(
                    f"Gladia utterance {index} word {word_index} timing is invalid"
                )
            previous_word_start = word_start
        if text.strip():
            rendered_text.append(text.strip())

    full_words = normalized_words(transcription["full_transcript"])
    utterance_words = normalized_words(" ".join(rendered_text))
    if full_words != utterance_words:
        raise ValueError("Gladia full transcript and utterances disagree")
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
    raise RuntimeError("Gladia retry loop exhausted")


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    languages: Iterable[str] | None = ("az",),
    code_switching: bool = False,
    diarize: bool = True,
    min_speakers: int = 1,
    max_speakers: int = 2,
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
        raise ValueError("Gladia API key is required")
    if audio.stat().st_size <= 0:
        raise ValueError("Gladia audio must be non-empty")
    if (
        timeout_sec <= 0
        or poll_interval_sec < 0
        or max_attempts <= 0
        or retry_delay_sec < 0
    ):
        raise ValueError("Gladia timeout/attempt settings are invalid")

    config = configuration(
        languages=languages,
        code_switching=code_switching,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    source_id = file_source_id(audio)
    client = session or requests.Session()
    owns_client = session is None
    headers = {
        "x-gladia-key": api_key,
        "Accept": "application/json",
        "User-Agent": "AzCall/0.5",
    }
    started = time.monotonic()
    request_count = 0
    job_id: str | None = None
    request_timeout = min(max(timeout_sec, 1.0), 120.0)
    try:
        content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"

        def upload_request() -> object:
            with audio.open("rb") as handle:
                return client.post(
                    f"{GLADIA_API_BASE_URL}/upload",
                    headers=headers,
                    files={"audio": (audio.name, handle, content_type)},
                    timeout=request_timeout,
                )

        uploaded, attempts = _request_with_retries(
            upload_request,
            expected_statuses={200},
            api_key=api_key,
            max_attempts=max_attempts,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        audio_url = str(uploaded.get("audio_url") or "")
        if not audio_url.startswith("https://"):
            raise ValueError("Gladia upload response has no HTTPS audio_url")

        payload = {
            "audio_url": audio_url,
            "model": DEFAULT_MODEL,
            "language_config": {
                "languages": config["languages"],
                "code_switching": config["code_switching"],
            },
            "diarization": config["diarization"],
            "diarization_config": {
                "number_of_speakers": config["max_speakers"],
                "min_speakers": config["min_speakers"],
                "max_speakers": config["max_speakers"],
            },
            "custom_metadata": {"azcall_source_id": source_id},
        }
        created, attempts = _request_with_retries(
            lambda: client.post(
                f"{GLADIA_API_BASE_URL}/pre-recorded",
                headers={**headers, "Content-Type": "application/json"},
                json=payload,
                timeout=request_timeout,
            ),
            expected_statuses={200, 201},
            api_key=api_key,
            # The public contract documents no idempotency key. Retrying an
            # ambiguous asynchronous create could duplicate billing and leave
            # an unknown remote job that this client cannot clean up.
            max_attempts=1,
            retry_delay_sec=retry_delay_sec,
        )
        request_count += attempts
        job_id = str(created.get("id") or "")
        if not job_id:
            raise ValueError("Gladia create response has no job id")

        deadline = started + timeout_sec
        while True:
            status, attempts = _request_with_retries(
                lambda: client.get(
                    f"{GLADIA_API_BASE_URL}/pre-recorded/{job_id}",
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
            if state == "done":
                return (
                    _validate_completed_payload(status),
                    time.monotonic() - started,
                    request_count,
                )
            if state == "error":
                code = status.get("error_code")
                raise RuntimeError(f"Gladia transcription failed: {code or 'provider_error'}")
            if state not in {"queued", "processing"}:
                raise ValueError(f"Unknown Gladia transcription status: {state or 'missing'}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Gladia transcription timed out")
            if poll_interval_sec:
                time.sleep(poll_interval_sec)
    finally:
        if cleanup and job_id:
            try:
                client.delete(
                    f"{GLADIA_API_BASE_URL}/pre-recorded/{job_id}",
                    headers=headers,
                    timeout=request_timeout,
                )
            except requests.RequestException:
                pass
        if owns_client:
            client.close()


def _speaker_label(value: object) -> str:
    if isinstance(value, bool):
        return "unknown"
    try:
        speaker = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return f"speaker_{speaker}" if speaker >= 0 else "unknown"


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    request_count: int,
    languages: Iterable[str] | None = ("az",),
    code_switching: bool = False,
    diarize: bool = True,
    min_speakers: int = 1,
    max_speakers: int = 2,
) -> dict:
    payload = _validate_completed_payload(response)
    audio = Path(audio_path).resolve()
    source_id = file_source_id(audio)
    custom_metadata = payload.get("custom_metadata")
    if not isinstance(custom_metadata, dict) or custom_metadata.get(
        "azcall_source_id"
    ) != source_id:
        raise ValueError("Gladia result source metadata does not match the audio")
    profile = AudioInspector().inspect(audio)
    config = configuration(
        languages=languages,
        code_switching=code_switching,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    transcript = payload["result"]["transcription"]
    full_text = str(transcript["full_transcript"]).strip()
    segments: list[dict] = []
    speakers: set[str] = set()
    detected_languages = {
        str(value).strip().lower()
        for value in transcript.get("languages", [])
        if str(value).strip()
    }
    word_timestamps_returned = False
    for utterance in transcript["utterances"]:
        text = str(utterance["text"]).strip()
        if not text:
            continue
        speaker = _speaker_label(utterance.get("speaker")) if diarize else "unknown"
        if speaker != "unknown":
            speakers.add(speaker)
        language = str(utterance.get("language") or "").strip().lower()
        if language:
            detected_languages.add(language)
        words: list[dict] = []
        for raw_word in utterance["words"]:
            rendered = str(raw_word["word"]).strip()
            if not rendered:
                continue
            probability = raw_word.get("confidence")
            try:
                confidence = float(probability) if probability is not None else None
            except (TypeError, ValueError):
                confidence = None
            word = {
                "text": rendered,
                "normalized": " ".join(normalized_words(rendered)),
                "start": round(float(raw_word["start"]), 3),
                "end": round(float(raw_word["end"]), 3),
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "probability": confidence,
                "probability_source": (
                    "gladia_native_word_confidence" if confidence is not None else None
                ),
            }
            words.append(word)
        word_timestamps_returned = word_timestamps_returned or bool(words)
        segments.append(
            {
                "start": round(float(utterance["start"]), 3),
                "end": round(float(utterance["end"]), 3),
                "text": text,
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "words": words,
                "provider_language": language or None,
                "provider_confidence": utterance.get("confidence"),
                "channel": utterance.get("channel"),
            }
        )

    duration = float(profile.duration_sec)
    word_count = len(normalized_words(full_text))
    maximum_words = max(
        MIN_TRANSCRIPT_WORD_LIMIT,
        math.ceil(duration * MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND),
    )
    if word_count > maximum_words:
        raise ValueError(
            "Gladia transcript density exceeded the fail-closed limit: "
            f"{word_count} words for {duration:.3f}s audio; maximum {maximum_words}"
        )
    speaker_evidence = bool(diarize and speakers)
    provider_metadata = payload["result"].get("metadata")
    provider_duration = None
    if isinstance(provider_metadata, dict):
        raw_duration = provider_metadata.get("audio_duration")
        if isinstance(raw_duration, (int, float)) and not isinstance(raw_duration, bool):
            provider_duration = round(float(raw_duration), 3)
    digest = configuration_digest(config)
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "status": "completed",
        "source_id": source_id,
        "provider": "gladia",
        "model": DEFAULT_MODEL,
        "model_family": "gladia-solaria",
        "configuration": config,
        "configuration_digest": digest,
        "audio": asdict(profile),
        "transcript": {
            "name": "gladia-solaria-1",
            "model": DEFAULT_MODEL,
            "language": (
                next(iter(detected_languages))
                if len(detected_languages) == 1
                else ("multilingual" if detected_languages else None)
            ),
            "audio_duration_sec": duration,
            "provider_duration_sec": provider_duration,
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "text": full_text,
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
            "strategy": "gladia_solaria1_native_utterance_diarization",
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
            "source": "gladia_native_utterance_and_word_timing",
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
            "detected_languages": sorted(detected_languages),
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
    languages: Iterable[str] | None = ("az",),
    code_switching: bool = False,
    diarize: bool = True,
    min_speakers: int = 1,
    max_speakers: int = 2,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    cleanup: bool = True,
) -> dict:
    response, elapsed, request_count = transcribe(
        audio_path=audio_path,
        api_key=api_key,
        languages=languages,
        code_switching=code_switching,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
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
        languages=languages,
        code_switching=code_switching,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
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
        raise ValueError(f"Invalid Gladia cache file: {path.name}") from error
    if result.get("source_id") != source_id:
        raise ValueError(f"Cached Gladia source mismatch: {path.name}")
    if result.get("provider") != "gladia" or result.get("model") != DEFAULT_MODEL:
        raise ValueError(f"Cached Gladia provider/model mismatch: {path.name}")
    if result.get("configuration_digest") != expected_configuration_digest:
        raise ValueError(f"Cached Gladia configuration mismatch: {path.name}")
    if result.get("status") != "completed":
        raise ValueError(f"Cached Gladia result is incomplete: {path.name}")
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    languages: Iterable[str] | None = ("az",),
    code_switching: bool = False,
    diarize: bool = True,
    min_speakers: int = 1,
    max_speakers: int = 2,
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
        raise ValueError("No Gladia packet tasks were selected")
    for task in tasks:
        if file_source_id(task["audio_path"]) != task["source_id"]:
            raise ValueError(f"Packet source_id mismatch for {task['call_id']}")

    config = configuration(
        languages=languages,
        code_switching=code_switching,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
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
                    languages=config["languages"],
                    code_switching=code_switching,
                    diarize=diarize,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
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
            f"[{index}/{len(tasks)}] Gladia {task['call_id']}: "
            f"words={row['word_count']} speakers={len(row['speaker_ids'])}",
            flush=True,
        )

    completed_call_ids = {row["call_id"] for row in rows}
    summary = {
        "schema_version": 1,
        "provider": "gladia",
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
