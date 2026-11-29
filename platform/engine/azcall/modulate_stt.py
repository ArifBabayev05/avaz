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


MODULATE_BATCH_URL = "https://platform.modulate.ai/api/velma-2-stt-batch"
DEFAULT_MODEL = "velma-2-stt-batch"
API_CONTRACT_REVISION = "modulate-docs-2026-08-30"
MAX_FILE_BYTES = 100 * 1024 * 1024
ACCEPTED_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".flac",
    ".mov",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}
RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_TRANSCRIPT_WORD_LIMIT = 48


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def validate_custom_terms(terms: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        value = str(raw).strip()
        if not value:
            raise ValueError("Modulate custom terms cannot be blank")
        folded = value.casefold()
        if folded not in seen:
            normalized.append(value)
            seen.add(folded)
    if len(normalized) > 1000:
        raise ValueError("Modulate custom terms cannot exceed 1000 entries")
    serialized = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) >= 8000:
        raise ValueError("Serialized Modulate custom terms must be under 8000 characters")
    return normalized


def configuration(
    *,
    language: str | None = "az",
    diarize: bool = True,
    custom_terms: Iterable[str] = (),
) -> dict:
    normalized_language = str(language or "").strip().lower() or None
    if normalized_language is not None:
        primary = normalized_language.split("-", 1)[0]
        if len(primary) != 2 or not primary.isalpha():
            raise ValueError("Modulate language must be an ISO 639-1 or BCP 47 code")
    return {
        "endpoint": MODULATE_BATCH_URL,
        "model": DEFAULT_MODEL,
        "api_contract_revision": API_CONTRACT_REVISION,
        "language": normalized_language,
        "speaker_diarization": bool(diarize),
        "custom_terms": validate_custom_terms(custom_terms),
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
    raw = payload.get("detail") or payload.get("message") or payload.get("error")
    detail = str(raw or "provider_error").replace("\n", " ")[:500]
    return detail.replace(api_key, "[redacted]") if api_key else detail


def _validate_response(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Modulate response must be a JSON object")
    if not isinstance(payload.get("text"), str):
        raise ValueError("Modulate response has no transcript text")
    duration_ms = payload.get("duration_ms")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)):
        raise ValueError("Modulate response has no numeric duration_ms")
    if float(duration_ms) < 0:
        raise ValueError("Modulate response duration_ms cannot be negative")
    utterances = payload.get("utterances")
    if not isinstance(utterances, list):
        raise ValueError("Modulate response has no utterances array")
    previous_start = -1.0
    rendered: list[str] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict):
            raise ValueError(f"Modulate utterance {index} must be an object")
        text = utterance.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Modulate utterance {index} has no text")
        try:
            start_ms = float(utterance["start_ms"])
            utterance_duration_ms = float(utterance["duration_ms"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Modulate utterance {index} has invalid timing"
            ) from error
        if start_ms < 0 or utterance_duration_ms < 0:
            raise ValueError(f"Modulate utterance {index} timing cannot be negative")
        if start_ms < previous_start:
            raise ValueError("Modulate utterances are not ordered by start time")
        previous_start = start_ms
        if text.strip():
            rendered.append(text.strip())
    full_words = normalized_words(payload["text"])
    utterance_words = normalized_words(" ".join(rendered))
    if full_words != utterance_words:
        raise ValueError("Modulate text and utterance transcripts disagree")
    return payload


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    language: str | None = "az",
    diarize: bool = True,
    custom_terms: Iterable[str] = (),
    timeout_sec: float = 300.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    session: requests.Session | None = None,
) -> tuple[dict, float, int]:
    audio = Path(audio_path).resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    if not api_key.strip():
        raise ValueError("Modulate API key is required")
    if audio.suffix.lower() not in ACCEPTED_EXTENSIONS:
        raise ValueError(f"Unsupported Modulate audio extension: {audio.suffix}")
    size = audio.stat().st_size
    if size <= 0 or size > MAX_FILE_BYTES:
        raise ValueError("Modulate audio must be non-empty and at most 100 MB")
    if timeout_sec <= 0 or max_attempts <= 0 or retry_delay_sec < 0:
        raise ValueError("Modulate timeout/attempts must be positive")

    config = configuration(
        language=language, diarize=diarize, custom_terms=custom_terms
    )
    fields = {"speaker_diarization": str(diarize).lower()}
    if config["language"]:
        fields["language"] = str(config["language"])
    if config["custom_terms"]:
        fields["config"] = json.dumps(
            {"custom_terms": config["custom_terms"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    client = session or requests.Session()
    owns_client = session is None
    started = time.monotonic()
    content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    try:
        for attempt in range(1, max_attempts + 1):
            try:
                with audio.open("rb") as handle:
                    response = client.post(
                        MODULATE_BATCH_URL,
                        headers={
                            "X-API-Key": api_key,
                            "Accept": "application/json",
                            "User-Agent": "AzCall/0.5",
                        },
                        data=fields,
                        files={"upload_file": (audio.name, handle, content_type)},
                        timeout=timeout_sec,
                    )
            except (requests.ConnectionError, requests.Timeout):
                if attempt >= max_attempts:
                    raise
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            status_code = int(response.status_code)
            if status_code == 200:
                try:
                    payload = response.json()
                except ValueError as error:
                    raise ValueError("Modulate response is not valid JSON") from error
                return _validate_response(payload), time.monotonic() - started, attempt
            if status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            detail = _error_detail(response, api_key)
            raise RuntimeError(f"Modulate HTTP {status_code}: {detail}")
    finally:
        if owns_client:
            client.close()
    raise RuntimeError("Modulate retry loop exhausted")


def _speaker_label(value: object) -> str:
    if isinstance(value, bool):
        return "unknown"
    try:
        speaker = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return f"speaker_{speaker}" if speaker >= 1 else "unknown"


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    attempt_count: int,
    language: str | None = "az",
    diarize: bool = True,
    custom_terms: Iterable[str] = (),
) -> dict:
    payload = _validate_response(response)
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    config = configuration(
        language=language, diarize=diarize, custom_terms=custom_terms
    )
    digest = configuration_digest(config)

    segments: list[dict] = []
    detected_languages: set[str] = set()
    speakers: set[str] = set()
    for utterance in payload["utterances"]:
        text = str(utterance["text"]).strip()
        if not text:
            continue
        start = round(float(utterance["start_ms"]) / 1000.0, 3)
        end = round(
            (float(utterance["start_ms"]) + float(utterance["duration_ms"]))
            / 1000.0,
            3,
        )
        speaker = _speaker_label(utterance.get("speaker"))
        provider_language = str(utterance.get("language") or "").strip().lower()
        if provider_language:
            detected_languages.add(provider_language)
        if speaker != "unknown":
            speakers.add(speaker)
        segments.append(
            {
                "start": start,
                "end": end,
                "text": text,
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "words": [],
                "provider_language": provider_language or None,
                "utterance_uuid": utterance.get("utterance_uuid"),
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
            "Modulate transcript density exceeded the fail-closed limit: "
            f"{word_count} words for {duration:.3f}s audio; maximum {maximum_words}"
        )
    speaker_evidence = bool(diarize and speakers)
    provider_duration = round(float(payload["duration_ms"]) / 1000.0, 3)
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "status": "completed",
        "source_id": file_source_id(audio),
        "provider": "modulate",
        "model": DEFAULT_MODEL,
        "model_family": "modulate-velma-multilingual",
        "configuration": config,
        "configuration_digest": digest,
        "audio": asdict(profile),
        "transcript": {
            "name": "modulate-velma-2-multilingual",
            "model": DEFAULT_MODEL,
            "language": (
                next(iter(detected_languages))
                if len(detected_languages) == 1
                else ("multilingual" if detected_languages else config["language"])
            ),
            "audio_duration_sec": duration,
            "provider_duration_sec": provider_duration,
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
            "strategy": "modulate_velma2_native_utterance_diarization",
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
            "word_timestamps_returned": False,
            "speaker_labels_returned": speaker_evidence,
            "native_roles_returned": False,
            "overlap_evidence_returned": False,
        },
        "evaluation_capabilities": {
            "source": "modulate_utterance_timing",
            "text": True,
            "segment_roles": False,
            "time_alignment": bool(segments),
            "diarization": speaker_evidence,
            "word_timestamps": False,
        },
        "transport_audit": {
            "attempt_count": int(attempt_count),
            "api_contract_revision": API_CONTRACT_REVISION,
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
    language: str | None = "az",
    diarize: bool = True,
    custom_terms: Iterable[str] = (),
    timeout_sec: float = 300.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> dict:
    response, elapsed, attempt_count = transcribe(
        audio_path=audio_path,
        api_key=api_key,
        language=language,
        diarize=diarize,
        custom_terms=custom_terms,
        timeout_sec=timeout_sec,
        max_attempts=max_attempts,
        retry_delay_sec=retry_delay_sec,
    )
    result = normalize_response(
        response=response,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        attempt_count=attempt_count,
        language=language,
        diarize=diarize,
        custom_terms=custom_terms,
    )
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
        raise ValueError(f"Invalid Modulate cache file: {path.name}") from error
    if result.get("source_id") != source_id:
        raise ValueError(f"Cached Modulate source mismatch: {path.name}")
    if result.get("provider") != "modulate" or result.get("model") != DEFAULT_MODEL:
        raise ValueError(f"Cached Modulate provider/model mismatch: {path.name}")
    if result.get("configuration_digest") != expected_configuration_digest:
        raise ValueError(f"Cached Modulate configuration mismatch: {path.name}")
    if result.get("status") != "completed":
        raise ValueError(f"Cached Modulate result is incomplete: {path.name}")
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    language: str | None = "az",
    diarize: bool = True,
    custom_terms: Iterable[str] = (),
    timeout_sec: float = 300.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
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
        raise ValueError("No Modulate packet tasks were selected")
    for task in tasks:
        observed_source = file_source_id(task["audio_path"])
        if observed_source != task["source_id"]:
            raise ValueError(f"Packet source_id mismatch for {task['call_id']}")

    config = configuration(
        language=language, diarize=diarize, custom_terms=custom_terms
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
                    language=language,
                    diarize=diarize,
                    custom_terms=config["custom_terms"],
                    timeout_sec=timeout_sec,
                    max_attempts=max_attempts,
                    retry_delay_sec=retry_delay_sec,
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
            f"[{index}/{len(tasks)}] Modulate {task['call_id']}: "
            f"words={row['word_count']} speakers={len(row['speaker_ids'])}",
            flush=True,
        )

    completed_call_ids = {row["call_id"] for row in rows}
    summary = {
        "schema_version": 1,
        "provider": "modulate",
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
