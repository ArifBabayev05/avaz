from __future__ import annotations

import json
import math
import mimetypes
import ssl
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict
from pathlib import Path

import certifi

from .audio import AudioInspector
from .stt_benchmark import file_source_id, packet_audio


ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"
ELEVENLABS_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}


def encode_multipart(
    *, fields: dict[str, str | list[str]], audio_path: str | Path
) -> tuple[bytes, str]:
    audio = Path(audio_path)
    boundary = f"----AzCall{uuid.uuid4().hex}"
    body = bytearray()

    def append_line(value: str | bytes = b"") -> None:
        body.extend(value.encode("utf-8") if isinstance(value, str) else value)
        body.extend(b"\r\n")

    for name, raw_value in fields.items():
        values = raw_value if isinstance(raw_value, list) else [raw_value]
        for value in values:
            append_line(f"--{boundary}")
            append_line(f'Content-Disposition: form-data; name="{name}"')
            append_line()
            append_line(value)

    content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    append_line(f"--{boundary}")
    append_line(
        f'Content-Disposition: form-data; name="file"; filename="{audio.name}"'
    )
    append_line(f"Content-Type: {content_type}")
    append_line()
    body.extend(audio.read_bytes())
    append_line()
    append_line(f"--{boundary}--")
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    language_code: str = "aze",
    model_id: str = "scribe_v2",
    diarize: bool = True,
    num_speakers: int | None = None,
    diarization_threshold: float | None = 0.1,
    detect_speaker_roles: bool = True,
    keyterms: list[str] | None = None,
    timeout_sec: float = 300.0,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> tuple[dict, float]:
    if not diarize and detect_speaker_roles:
        raise ValueError("detect_speaker_roles requires diarization")
    if not diarize and num_speakers is not None:
        raise ValueError("num_speakers requires diarization")
    if not diarize and diarization_threshold is not None:
        raise ValueError("diarization_threshold requires diarization")
    if num_speakers is not None and not 1 <= num_speakers <= 32:
        raise ValueError("num_speakers must be between 1 and 32")
    if diarization_threshold is not None:
        if num_speakers is not None:
            raise ValueError(
                "diarization_threshold requires automatic speaker count"
            )
        if not 0.1 <= diarization_threshold <= 0.4:
            raise ValueError("diarization_threshold must be between 0.1 and 0.4")
    if timeout_sec <= 0 or max_attempts <= 0 or retry_delay_sec < 0:
        raise ValueError("ElevenLabs request settings are invalid")
    normalized_keyterms = _validate_keyterms(keyterms)
    fields: dict[str, str | list[str]] = {
        "model_id": model_id,
        "language_code": language_code,
        "tag_audio_events": "false",
        "timestamps_granularity": "word",
        "diarize": str(diarize).lower(),
        "detect_speaker_roles": str(detect_speaker_roles).lower(),
        "temperature": "0",
        "seed": "0",
    }
    if model_id == "scribe_v2":
        fields["no_verbatim"] = "false"
    if num_speakers is not None:
        fields["num_speakers"] = str(num_speakers)
    if diarization_threshold is not None:
        fields["diarization_threshold"] = str(diarization_threshold)
    if normalized_keyterms:
        fields["keyterms"] = normalized_keyterms
    body, content_type = encode_multipart(fields=fields, audio_path=audio_path)
    request = urllib.request.Request(
        ELEVENLABS_STT_URL,
        data=body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": content_type,
            "Accept": "application/json",
            "User-Agent": "AzCall/0.5",
        },
        method="POST",
    )
    started = time.monotonic()
    result = None
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=timeout_sec,
                context=ELEVENLABS_TLS_CONTEXT,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            if (
                error.code in RETRYABLE_HTTP_STATUS_CODES
                and attempt < max_attempts
            ):
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            safe_detail = detail.replace(api_key, "[redacted]")
            raise RuntimeError(
                f"ElevenLabs HTTP {error.code}: {safe_detail}"
            ) from error
        except urllib.error.URLError as error:
            if attempt < max_attempts:
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            raise RuntimeError(f"ElevenLabs request failed: {error.reason}") from error
    if result is None:
        raise RuntimeError("ElevenLabs request exhausted without a response")
    elapsed = time.monotonic() - started
    if not isinstance(result.get("text"), str):
        raise ValueError("ElevenLabs response has no transcript text")
    if not isinstance(result.get("words"), list):
        raise ValueError("ElevenLabs response has no word timestamps")
    return result, elapsed


def _validate_keyterms(keyterms: list[str] | None) -> list[str]:
    if not keyterms:
        return []
    if len(keyterms) > 1000:
        raise ValueError("keyterms cannot contain more than 1000 items")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in keyterms:
        value = str(raw).strip()
        if not value:
            raise ValueError("keyterms cannot contain empty values")
        if len(value) >= 50:
            raise ValueError("each keyterm must be shorter than 50 characters")
        if len(value.split()) > 5:
            raise ValueError("each keyterm can contain at most 5 words")
        if any(character in value for character in "<>{}[]\\"):
            raise ValueError("keyterm contains an unsupported character")
        folded = value.casefold()
        if folded not in seen:
            normalized.append(value)
            seen.add(folded)
    return normalized


def _probability(word: dict) -> float | None:
    value = word.get("logprob")
    if value is None:
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return round(math.exp(min(parsed, 0.0)), 4)


def _provider_native_roles_returned(result: dict) -> bool:
    capabilities = result.get("capabilities", {})
    if capabilities.get("native_roles_returned") is True:
        return True
    identity = result.get("role_identity", {})
    return bool(
        identity.get("provider_native_labels_returned") is True
        or (
            identity.get("source") == "provider_native_role"
            and identity.get("verified") is True
        )
    )


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    model_id: str = "scribe_v2",
    roles_requested: bool = True,
    keyterms: list[str] | None = None,
) -> dict:
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    words: list[dict] = []
    for raw in response.get("words", []):
        if raw.get("type") != "word":
            continue
        text = str(raw.get("text") or "").strip()
        if not text or raw.get("start") is None or raw.get("end") is None:
            continue
        speaker_id = str(raw.get("speaker_id") or "unknown")
        role = {"agent": "operator", "customer": "customer"}.get(
            speaker_id, "unknown"
        )
        words.append(
            {
                "start": round(float(raw["start"]), 3),
                "end": round(float(raw["end"]), 3),
                "text": text,
                "probability": _probability(raw),
                "speaker": speaker_id,
                "role": role,
                "overlap": False,
                "speaker_confidence": None,
                "speaker_candidates": [],
                "attribution": (
                    "provider_native_role"
                    if speaker_id in {"agent", "customer"}
                    else "provider_diarization"
                ),
            }
        )

    segments: list[dict] = []
    for word in words:
        speaker = word["speaker"]
        if (
            not segments
            or segments[-1]["speaker"] != speaker
            or word["start"] - segments[-1]["end"] > 1.0
        ):
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "text": word["text"],
                    "speaker": speaker,
                    "role": word["role"],
                    "words": [word],
                }
            )
        else:
            segment = segments[-1]
            segment["end"] = word["end"]
            segment["text"] = f"{segment['text']} {word['text']}"
            segment["words"].append(word)

    duration = float(profile.duration_sec)
    role_counts = {
        role: sum(word["role"] == role for word in words)
        for role in ("operator", "customer", "unknown")
    }
    native_role_word_count = role_counts["operator"] + role_counts["customer"]
    native_role_coverage = native_role_word_count / max(len(words), 1)
    # Short repair clips often contain only one side of the call. A native
    # agent/customer label is still useful there; missing labels remain unknown.
    native_roles_returned = native_role_word_count > 0
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "source_id": file_source_id(audio),
        "provider": "elevenlabs",
        "model": model_id,
        "model_family": "elevenlabs-scribe",
        "audio": asdict(profile),
        "transcript": {
            "name": f"elevenlabs-{model_id.replace('_', '-')}",
            "model": model_id,
            "language": response.get("language_code"),
            "language_probability": response.get("language_probability"),
            "audio_duration_sec": duration,
            "speech_duration_sec": profile.vad_speech_sec,
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "text": response.get("text", ""),
            "segments": segments,
        },
        "role_mapping": {"agent": "operator", "customer": "customer"},
        "configuration": {
            "keyterms": list(keyterms or []),
            "keyterm_count": len(keyterms or []),
        },
        "role_identity": {
            "source": "provider_native_role" if native_roles_returned else "unverified",
            "verified": False,
            "provider_native_labels_returned": native_roles_returned,
            "native_role_word_coverage": round(native_role_coverage, 4),
            "all_words_have_native_roles": bool(words) and role_counts["unknown"] == 0,
            "requires_human_gold": native_roles_returned,
            "requested": roles_requested,
        },
        "capabilities": {
            "word_timestamps_returned": bool(words),
            "speaker_labels_returned": any(
                word["speaker"] != "unknown" for word in words
            ),
            "native_roles_returned": native_roles_returned,
            "native_role_word_coverage": round(native_role_coverage, 4),
            "all_words_have_native_roles": bool(words) and role_counts["unknown"] == 0,
        },
        "summary": {
            "status": "completed",
            "word_count": len(words),
            "role_word_counts": role_counts,
            "speaker_ids": sorted({word["speaker"] for word in words}),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def run(
    *,
    audio_path: str | Path,
    output_path: str | Path,
    api_key: str,
    language_code: str = "aze",
    model_id: str = "scribe_v2",
    diarize: bool = True,
    num_speakers: int | None = None,
    diarization_threshold: float | None = 0.1,
    detect_speaker_roles: bool = True,
    keyterms: list[str] | None = None,
    timeout_sec: float = 300.0,
) -> dict:
    normalized_keyterms = _validate_keyterms(keyterms)
    response, elapsed = transcribe(
        audio_path=audio_path,
        api_key=api_key,
        language_code=language_code,
        model_id=model_id,
        diarize=diarize,
        num_speakers=num_speakers,
        diarization_threshold=diarization_threshold,
        detect_speaker_roles=detect_speaker_roles,
        keyterms=normalized_keyterms,
        timeout_sec=timeout_sec,
    )
    result = normalize_response(
        response=response,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        model_id=model_id,
        roles_requested=detect_speaker_roles,
        keyterms=normalized_keyterms,
    )
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def add_result_to_review_packet(
    *,
    result_path: str | Path,
    packet_dir: str | Path,
    call_id: str,
    label: str = "ElevenLabs / Scribe v2 roles t0.10",
) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    if result.get("provider") != "elevenlabs":
        raise ValueError("Result is not an ElevenLabs prediction")
    if not _provider_native_roles_returned(result):
        raise ValueError("ElevenLabs result has no provider-native role labels")

    packet_root = Path(packet_dir).resolve()
    manifest_path = packet_root / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    call = next(
        (item for item in manifest.get("calls", []) if item.get("call_id") == call_id),
        None,
    )
    if call is None:
        raise ValueError(f"Unknown review call: {call_id}")
    if str(call.get("source_id", "")) != str(result.get("source_id", "")):
        raise ValueError("ElevenLabs result source does not match review call")

    candidates = dict(call.get("candidates", {}))
    candidates[label] = [
        {
            "start": round(float(segment["start"]), 3),
            "end": round(float(segment["end"]), 3),
            "role": str(segment.get("role", "unknown")),
            "text": str(segment.get("text", "")).strip(),
        }
        for segment in result.get("transcript", {}).get("segments", [])
        if str(segment.get("text", "")).strip()
    ]
    call["candidates"] = candidates
    call.setdefault("candidate_role_identity", {})[label] = {
        **result["role_identity"],
        "verified": False,
        "provider_native_labels_returned": True,
        "requires_human_gold": True,
    }
    model_names = [name for name in manifest.get("model_names", []) if name != label]
    manifest["model_names"] = model_names + [label]
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return {
        "call_id": call_id,
        "label": label,
        "segment_count": len(candidates[label]),
        "role_identity": call["candidate_role_identity"][label],
        "private": True,
    }


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    language_code: str = "aze",
    model_id: str = "scribe_v2",
    diarize: bool = True,
    num_speakers: int | None = None,
    diarization_threshold: float | None = 0.1,
    detect_speaker_roles: bool = True,
    keyterms: list[str] | None = None,
    timeout_sec: float = 300.0,
    call_ids: set[str] | None = None,
) -> dict:
    normalized_keyterms = _validate_keyterms(keyterms)
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if not tasks:
        raise ValueError("No ElevenLabs packet tasks were selected")

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, task in enumerate(tasks, start=1):
        result_path = destination / f"{task['call_id']}.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("source_id") != task["source_id"]:
                raise ValueError(f"Cached source mismatch for {task['call_id']}")
        else:
            result = run(
                audio_path=task["audio_path"],
                output_path=result_path,
                api_key=api_key,
                language_code=language_code,
                model_id=model_id,
                diarize=diarize,
                num_speakers=num_speakers,
                diarization_threshold=diarization_threshold,
                detect_speaker_roles=detect_speaker_roles,
                keyterms=normalized_keyterms,
                timeout_sec=timeout_sec,
            )
        row = {"call_id": task["call_id"], **result["summary"]}
        row["provider_native_role_labels_returned"] = _provider_native_roles_returned(
            result
        )
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] ElevenLabs {task['call_id']}: "
            f"words={row['word_count']} roles={row['role_word_counts']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "provider": "elevenlabs",
        "model": model_id,
        "configuration": {
            "language_code": language_code,
            "diarize": diarize,
            "num_speakers": num_speakers,
            "diarization_threshold": diarization_threshold,
            "detect_speaker_roles": detect_speaker_roles,
            "keyterms": normalized_keyterms,
            "keyterm_count": len(normalized_keyterms),
        },
        "call_count": len(rows),
        "provider_native_role_calls": sum(
            row["provider_native_role_labels_returned"] for row in rows
        ),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "calls": rows,
        "accuracy_status": "awaiting_human_reference",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
