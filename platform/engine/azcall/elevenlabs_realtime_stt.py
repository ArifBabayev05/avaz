from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import ssl
import time
from dataclasses import asdict
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import urlencode

import certifi

from .audio import AudioInspector, pcm16_chunks
from .elevenlabs_stt import _validate_keyterms
from .quality import normalized_words
from .stt_benchmark import file_source_id, packet_audio


ELEVENLABS_REALTIME_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
DEFAULT_REALTIME_MODEL = "scribe_v2_realtime"
DEFAULT_AUDIO_FORMAT = "pcm_16000"
ERROR_EVENTS = {
    "auth_error",
    "quota_exceeded",
    "transcriber_error",
    "input_error",
    "invalid_request",
    "error",
    "commit_throttled",
    "unaccepted_terms",
    "rate_limited",
    "queue_overflow",
    "resource_exhausted",
    "session_time_limit_exceeded",
    "chunk_size_exceeded",
    "insufficient_audio_activity",
}
SUPPORTED_AUDIO_FORMATS = {
    "pcm_8000",
    "pcm_16000",
    "pcm_22050",
    "pcm_24000",
    "pcm_44100",
    "pcm_48000",
    "ulaw_8000",
}


def _realtime_keyterms(keyterms: list[str] | None) -> list[str]:
    normalized = _validate_keyterms(keyterms)
    if len(normalized) > 50:
        raise ValueError("Realtime keyterms cannot contain more than 50 items")
    return normalized


def realtime_configuration(
    *,
    model_id: str = DEFAULT_REALTIME_MODEL,
    language_code: str | None = "aze",
    audio_format: str = DEFAULT_AUDIO_FORMAT,
    chunk_ms: int = 100,
    pace_audio: bool = True,
    keyterms: list[str] | None = None,
) -> dict:
    normalized_keyterms = _realtime_keyterms(keyterms)
    rendered_keyterms = json.dumps(
        normalized_keyterms, ensure_ascii=False, separators=(",", ":")
    )
    return {
        "model_id": model_id,
        "language_code": language_code,
        "audio_format": audio_format,
        "commit_strategy": "manual",
        "include_timestamps": True,
        "include_language_detection": True,
        "no_verbatim": False,
        "chunk_ms": chunk_ms,
        "pace_audio": pace_audio,
        "keyterms": normalized_keyterms,
        "keyterms_sha256": hashlib.sha256(
            rendered_keyterms.encode("utf-8")
        ).hexdigest(),
    }


def build_realtime_url(
    *,
    model_id: str = DEFAULT_REALTIME_MODEL,
    language_code: str | None = "aze",
    audio_format: str = DEFAULT_AUDIO_FORMAT,
    keyterms: list[str] | None = None,
) -> str:
    if not model_id.strip():
        raise ValueError("Realtime model id is required")
    if audio_format not in SUPPORTED_AUDIO_FORMATS:
        raise ValueError(f"Unsupported realtime audio format: {audio_format}")
    normalized_keyterms = _realtime_keyterms(keyterms)
    query: list[tuple[str, str]] = [
        ("model_id", model_id),
        ("audio_format", audio_format),
        ("commit_strategy", "manual"),
        ("include_timestamps", "true"),
        ("include_language_detection", "true"),
        ("no_verbatim", "false"),
    ]
    if language_code is not None:
        normalized_language = language_code.strip()
        if not normalized_language:
            raise ValueError("Realtime language code cannot be empty")
        query.append(("language_code", normalized_language))
    query.extend(("keyterms", value) for value in normalized_keyterms)
    return f"{ELEVENLABS_REALTIME_URL}?{urlencode(query)}"


def _event(value: str | bytes) -> dict:
    try:
        decoded = json.loads(value.decode("utf-8") if isinstance(value, bytes) else value)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("ElevenLabs realtime returned invalid JSON") from error
    if not isinstance(decoded, dict):
        raise RuntimeError("ElevenLabs realtime returned a non-object event")
    return decoded


def _provider_error(event: dict) -> RuntimeError:
    message = str(
        event.get("error")
        or event.get("message")
        or event.get("detail")
        or "unspecified provider error"
    )
    return RuntimeError(
        f"ElevenLabs realtime {event.get('message_type', 'error')}: {message[:1000]}"
    )


async def _stream_transcribe(
    *,
    chunks: list[bytes],
    api_key: str,
    url: str,
    chunk_ms: int,
    pace_audio: bool,
    receive_timeout_sec: float,
    connector: Callable | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[dict, dict]:
    if not api_key:
        raise ValueError("ElevenLabs API key is required")
    if not chunks:
        raise ValueError("Realtime input contains no audio chunks")
    if chunk_ms <= 0:
        raise ValueError("Chunk duration must be positive")
    if receive_timeout_sec <= 0:
        raise ValueError("Receive timeout must be positive")

    if connector is None:
        import websockets

        connector = websockets.connect
    tls = ssl.create_default_context(cafile=certifi.where())
    partial_count = 0
    committed_count = 0
    warning_count = 0
    message_count = 0
    committed_text = ""

    async with connector(
        url,
        additional_headers={"xi-api-key": api_key},
        ssl=tls,
        proxy=None,
        max_queue=128,
        max_size=4 * 1024 * 1024,
        open_timeout=15,
        close_timeout=10,
    ) as socket:
        try:
            first = _event(
                await asyncio.wait_for(socket.recv(), timeout=receive_timeout_sec)
            )
        except TimeoutError as error:
            raise RuntimeError("ElevenLabs realtime session start timed out") from error
        if first.get("message_type") in ERROR_EVENTS:
            raise _provider_error(first)
        if first.get("message_type") != "session_started":
            raise RuntimeError("ElevenLabs realtime did not start a session")
        session_config = first.get("config") if isinstance(first.get("config"), dict) else {}

        async def receive_final() -> dict:
            nonlocal partial_count, committed_count, warning_count, message_count
            nonlocal committed_text
            while True:
                event = _event(await socket.recv())
                message_count += 1
                event_type = str(event.get("message_type") or "")
                if event_type in ERROR_EVENTS:
                    raise _provider_error(event)
                if event_type == "warning":
                    warning_count += 1
                elif event_type == "partial_transcript":
                    partial_count += 1
                elif event_type == "committed_transcript":
                    committed_count += 1
                    committed_text = str(event.get("text") or "").strip()
                elif event_type == "committed_transcript_with_timestamps":
                    if not str(event.get("text") or "").strip() and committed_text:
                        event["text"] = committed_text
                    return event

        receiver = asyncio.create_task(receive_final())
        try:
            for index, chunk in enumerate(chunks):
                if receiver.done():
                    receiver.result()
                await socket.send(
                    json.dumps(
                        {
                            "message_type": "input_audio_chunk",
                            "audio_base_64": base64.b64encode(chunk).decode("ascii"),
                            "commit": index == len(chunks) - 1,
                        },
                        separators=(",", ":"),
                    )
                )
                if pace_audio:
                    await sleep(chunk_ms / 1000.0)
            try:
                final = await asyncio.wait_for(receiver, timeout=receive_timeout_sec)
            except TimeoutError as error:
                raise RuntimeError(
                    "ElevenLabs realtime final transcript timed out"
                ) from error
        finally:
            if not receiver.done():
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)

    audit = {
        "session_config": session_config,
        "server_message_count": message_count + 1,
        "partial_update_count": partial_count,
        "committed_transcript_count": committed_count,
        "warning_count": warning_count,
    }
    return final, audit


def _probability(raw: dict) -> float | None:
    value = raw.get("logprob")
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return round(math.exp(min(parsed, 0.0)), 4)


def _timestamp_words(response: dict) -> list[dict]:
    words: list[dict] = []
    for raw in response.get("words") or []:
        if not isinstance(raw, dict) or raw.get("type") != "word":
            continue
        text = str(raw.get("text") or "").strip()
        if not text or raw.get("start") is None or raw.get("end") is None:
            continue
        words.append(
            {
                "start": round(float(raw["start"]), 3),
                "end": round(float(raw["end"]), 3),
                "text": text,
                "probability": _probability(raw),
                "speaker": "unknown",
                "role": "unknown",
                "overlap": False,
                "speaker_confidence": None,
                "speaker_candidates": [],
                "attribution": "provider_word_timing_only",
            }
        )
    return words


def automatic_overall_timeout(
    *,
    streamed_duration_sec: float,
    pace_audio: bool,
    receive_timeout_sec: float,
) -> float:
    pacing_budget = streamed_duration_sec if pace_audio else 0.0
    return max(30.0, pacing_budget + receive_timeout_sec + 10.0)


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    model_id: str = DEFAULT_REALTIME_MODEL,
    language_code: str | None = "aze",
    chunk_ms: int = 100,
    pace_audio: bool = True,
    keyterms: list[str] | None = None,
    receive_timeout_sec: float = 20.0,
    overall_timeout_sec: float | None = None,
    connector: Callable | None = None,
) -> dict:
    path = Path(audio_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    configuration = realtime_configuration(
        model_id=model_id,
        language_code=language_code,
        chunk_ms=chunk_ms,
        pace_audio=pace_audio,
        keyterms=keyterms,
    )
    chunks, streamed_duration = pcm16_chunks(path, chunk_ms=chunk_ms)
    profile = AudioInspector().inspect(path)
    timeout = (
        float(overall_timeout_sec)
        if overall_timeout_sec is not None
        else automatic_overall_timeout(
            streamed_duration_sec=streamed_duration,
            pace_audio=pace_audio,
            receive_timeout_sec=receive_timeout_sec,
        )
    )
    if timeout <= 0:
        raise ValueError("Overall timeout must be positive")
    url = build_realtime_url(
        model_id=model_id,
        language_code=language_code,
        keyterms=configuration["keyterms"],
    )
    started = time.time()
    response, stream_audit = asyncio.run(
        asyncio.wait_for(
            _stream_transcribe(
                chunks=chunks,
                api_key=api_key,
                url=url,
                chunk_ms=chunk_ms,
                pace_audio=pace_audio,
                receive_timeout_sec=receive_timeout_sec,
                connector=connector,
            ),
            timeout=timeout,
        )
    )
    elapsed = time.time() - started
    text = str(response.get("text") or "").strip()
    if not text:
        raise ValueError("ElevenLabs realtime response has no transcript text")
    words = _timestamp_words(response)
    segments = []
    if words:
        segments.append(
            {
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "text": text,
                "speaker": "unknown",
                "role": "unknown",
                "words": words,
                "overlap": False,
            }
        )
    duration = float(profile.duration_sec)
    return {
        "schema_version": 1,
        "benchmark_type": "elevenlabs_realtime_text_aligned",
        "status": "completed",
        "source_id": file_source_id(path),
        "provider": "elevenlabs_realtime",
        "model": model_id,
        "model_family": "elevenlabs-scribe-realtime",
        "configuration": configuration,
        "audio": asdict(profile),
        "text": text,
        "transcript": {
            "name": f"elevenlabs-{model_id.replace('_', '-')}",
            "model": model_id,
            "language": response.get("language_code"),
            "audio_duration_sec": duration,
            "speech_duration_sec": profile.vad_speech_sec,
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(duration, 1e-9), 4),
            "text": text,
            "segments": segments,
        },
        "diarization": {"turns": [], "overlap_intervals": []},
        "role_mapping": {},
        "role_identity": {
            "source": "unavailable_realtime_api",
            "verified": False,
            "provider_native_labels_returned": False,
            "requires_human_gold": False,
            "requested": False,
        },
        "capabilities": {
            "live_streaming": True,
            "word_timestamps_returned": bool(words),
            "speaker_labels_returned": False,
            "native_roles_returned": False,
        },
        "evaluation_capabilities": {
            "source": "elevenlabs_scribe_v2_realtime",
            "text": True,
            "segment_roles": False,
            "time_alignment": bool(words),
            "diarization": False,
        },
        "stream_audit": {
            "chunk_ms": chunk_ms,
            "chunk_count": len(chunks),
            "streamed_duration_sec": round(streamed_duration, 3),
            "paced_realtime": pace_audio,
            "overall_timeout_sec": round(timeout, 3),
            **stream_audit,
        },
        "summary": {
            "status": "completed",
            "word_count": len(normalized_words(text)),
            "timestamp_word_count": len(words),
            "role_word_counts": {
                "operator": 0,
                "customer": 0,
                "unknown": len(words),
            },
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(duration, 1e-9), 4),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def run(
    *,
    audio_path: str | Path,
    output_path: str | Path,
    api_key: str,
    call_id: str | None = None,
    **kwargs,
) -> dict:
    result = transcribe(audio_path=audio_path, api_key=api_key, **kwargs)
    if call_id is not None:
        result["call_id"] = call_id
    _write_json(Path(output_path).resolve(), result)
    return result


def load_cached_result(
    path: str | Path,
    *,
    call_id: str,
    source_id: str,
    configuration: dict,
) -> dict | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    try:
        result = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        result.get("status") != "completed"
        or result.get("provider") != "elevenlabs_realtime"
        or result.get("model") != configuration["model_id"]
        or result.get("call_id") != call_id
        or result.get("source_id") != source_id
        or result.get("configuration") != configuration
        or not str(result.get("text") or "").strip()
    ):
        return None
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    model_id: str = DEFAULT_REALTIME_MODEL,
    language_code: str | None = "aze",
    chunk_ms: int = 100,
    pace_audio: bool = True,
    keyterms: list[str] | None = None,
    receive_timeout_sec: float = 20.0,
    overall_timeout_sec: float | None = None,
    call_ids: set[str] | None = None,
    connector: Callable | None = None,
) -> dict:
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if not tasks:
        raise ValueError("No ElevenLabs realtime packet tasks were selected")
    configuration = realtime_configuration(
        model_id=model_id,
        language_code=language_code,
        chunk_ms=chunk_ms,
        pace_audio=pace_audio,
        keyterms=keyterms,
    )
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    cache_hits = 0
    for index, task in enumerate(tasks, start=1):
        observed_source = file_source_id(task["audio_path"])
        if observed_source != task["source_id"]:
            raise ValueError(
                f"{task['call_id']} source_id does not match audio content"
            )
        destination = output / f"{task['call_id']}.json"
        result = load_cached_result(
            destination,
            call_id=task["call_id"],
            source_id=task["source_id"],
            configuration=configuration,
        )
        if result is None:
            result = run(
                audio_path=task["audio_path"],
                output_path=destination,
                api_key=api_key,
                call_id=task["call_id"],
                model_id=model_id,
                language_code=language_code,
                chunk_ms=chunk_ms,
                pace_audio=pace_audio,
                keyterms=keyterms,
                receive_timeout_sec=receive_timeout_sec,
                overall_timeout_sec=overall_timeout_sec,
                connector=connector,
            )
            state = "completed"
        else:
            cache_hits += 1
            state = "cached"
        rows.append(result)
        print(
            f"[{index}/{len(tasks)}] ElevenLabs realtime {task['call_id']}: "
            f"{state}, words={result['summary']['word_count']}",
            flush=True,
        )
    summary = {
        "schema_version": 1,
        "provider": "elevenlabs_realtime",
        "model": model_id,
        "configuration": configuration,
        "clip_count": len(rows),
        "completed_clip_count": len(rows),
        "failed_clip_count": 0,
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(
            sum(float(row["transcript"]["audio_duration_sec"]) for row in rows), 3
        ),
        "elapsed_sec": round(
            sum(float(row["summary"]["elapsed_sec"]) for row in rows), 3
        ),
        "word_count": sum(int(row["summary"]["word_count"]) for row in rows),
        "accuracy_status": "awaiting_human_reference",
        "calls": [
            {
                "call_id": row["call_id"],
                "source_id": row["source_id"],
                **row["summary"],
            }
            for row in rows
        ],
    }
    _write_json(output / "summary.json", summary)
    return summary
