from __future__ import annotations

import hashlib
import json
import mimetypes
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import requests

from .audio import AudioInspector
from .stt_benchmark import file_source_id, packet_audio


SONIOX_API_BASE_URL = "https://api.soniox.com/v1"
DEFAULT_MODEL = "stt-async-v5"
DEFAULT_DOMAIN_TERMS = (
    "Kontakt Home",
    "Kontakt Çağrı Mərkəzi",
    "Kapital Bank",
    "Birbank",
    "hissəli satış",
    "kredit müqaviləsi",
    "müştəri kodu",
    "hesab nömrəsi",
    "ödəniş",
    "kampaniya",
    "filial",
    "məhsul",
)


def context_fingerprint(context: dict | None) -> str | None:
    if not context:
        return None
    rendered = json.dumps(
        context,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def soniox_configuration(
    *,
    language_hints: Iterable[str],
    language_hints_strict: bool,
    diarize: bool,
    context: dict | None,
) -> dict:
    return {
        "language_hints": [str(value) for value in language_hints if str(value)],
        "language_hints_strict": bool(language_hints_strict),
        "diarize": bool(diarize),
        "context_enabled": bool(context),
        "context_term_count": len((context or {}).get("terms", [])),
        "context_sha256": context_fingerprint(context),
    }


def validate_cached_configuration(
    result: dict,
    *,
    model: str,
    language_hints: Iterable[str],
    language_hints_strict: bool,
    diarize: bool,
    context: dict | None,
) -> None:
    if result.get("provider") != "soniox":
        raise ValueError("Cached result is not a Soniox prediction")
    if result.get("model") != model:
        raise ValueError("Cached Soniox model does not match the requested model")
    expected = soniox_configuration(
        language_hints=language_hints,
        language_hints_strict=language_hints_strict,
        diarize=diarize,
        context=context,
    )
    if result.get("configuration") != expected:
        raise ValueError("Cached Soniox configuration does not match the requested run")


def _term_key(value: str) -> str:
    folded = unicodedata.normalize("NFKC", value).casefold()
    return unicodedata.normalize("NFC", folded.replace("i\u0307", "i"))


def domain_context(extra_terms: Iterable[str] = ()) -> dict:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in (*DEFAULT_DOMAIN_TERMS, *tuple(extra_terms)):
        value = str(raw).strip()
        if not value:
            continue
        if len(value) > 80:
            raise ValueError("Soniox context terms must be at most 80 characters")
        folded = _term_key(value)
        if folded not in seen:
            terms.append(value)
            seen.add(folded)
    if len(terms) > 100:
        raise ValueError("Soniox context cannot contain more than 100 terms")
    return {
        "general": [
            {"key": "language", "value": "Azerbaijani"},
            {
                "key": "setting",
                "value": "8 kHz telephone call between one operator and one customer",
            },
            {"key": "domain", "value": "Retail, banking, credit and payment support"},
            {"key": "speakers", "value": "2 speakers: operator and customer"},
        ],
        "terms": terms,
    }


def _error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return "invalid_response"
    if not isinstance(payload, dict):
        return "invalid_response"
    error_type = str(payload.get("error_type") or "provider_error")
    message = str(payload.get("message") or "").strip().replace("\n", " ")
    return f"{error_type}: {message[:300]}" if message else error_type


def _require_json(response: requests.Response, expected: set[int]) -> dict:
    if response.status_code not in expected:
        raise RuntimeError(
            f"Soniox HTTP {response.status_code}: {_error_detail(response)}"
        )
    try:
        payload = response.json()
    except ValueError as error:
        raise ValueError("Soniox response is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("Soniox response must be a JSON object")
    return payload


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    language_hints: Iterable[str] = ("az",),
    language_hints_strict: bool = True,
    diarize: bool = True,
    context: dict | None = None,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    cleanup: bool = True,
    session: requests.Session | None = None,
) -> tuple[dict, float]:
    audio = Path(audio_path).resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    if not api_key.strip():
        raise ValueError("Soniox API key is required")
    if timeout_sec <= 0 or poll_interval_sec < 0:
        raise ValueError("Soniox timeout must be positive and polling cannot be negative")

    client = session or requests.Session()
    client.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "AzCall/0.6",
        }
    )
    started = time.monotonic()
    file_id: str | None = None
    transcription_id: str | None = None
    request_timeout = min(max(timeout_sec, 1.0), 120.0)
    try:
        content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
        with audio.open("rb") as handle:
            upload = client.post(
                f"{SONIOX_API_BASE_URL}/files",
                files={"file": (audio.name, handle, content_type)},
                data={"client_reference_id": file_source_id(audio)},
                timeout=request_timeout,
            )
        uploaded = _require_json(upload, {200, 201})
        file_id = str(uploaded.get("id") or "")
        if not file_id:
            raise ValueError("Soniox file upload response has no id")

        hints = [str(value) for value in language_hints if str(value)]
        payload: dict[str, Any] = {
            "model": model,
            "file_id": file_id,
            "enable_speaker_diarization": diarize,
            "enable_language_identification": True,
        }
        if hints:
            payload["language_hints"] = hints
            payload["language_hints_strict"] = language_hints_strict
        if context:
            payload["context"] = context
        created = _require_json(
            client.post(
                f"{SONIOX_API_BASE_URL}/transcriptions",
                json=payload,
                timeout=request_timeout,
            ),
            {200, 201},
        )
        transcription_id = str(created.get("id") or "")
        if not transcription_id:
            raise ValueError("Soniox transcription response has no id")

        deadline = started + timeout_sec
        while True:
            status = _require_json(
                client.get(
                    f"{SONIOX_API_BASE_URL}/transcriptions/{transcription_id}",
                    timeout=request_timeout,
                ),
                {200},
            )
            state = str(status.get("status") or "")
            if state == "completed":
                break
            if state == "error":
                error_type = str(status.get("error_type") or "provider_error")
                message = str(status.get("error_message") or "")[:300]
                raise RuntimeError(f"Soniox transcription failed: {error_type}: {message}")
            if state not in {"queued", "processing"}:
                raise ValueError(f"Unknown Soniox transcription status: {state or 'missing'}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Soniox transcription timed out")
            time.sleep(poll_interval_sec)

        transcript = _require_json(
            client.get(
                f"{SONIOX_API_BASE_URL}/transcriptions/{transcription_id}/transcript",
                timeout=request_timeout,
            ),
            {200},
        )
        if not isinstance(transcript.get("text"), str):
            raise ValueError("Soniox transcript response has no text")
        if not isinstance(transcript.get("tokens"), list):
            raise ValueError("Soniox transcript response has no tokens")
        return transcript, time.monotonic() - started
    finally:
        if cleanup and transcription_id:
            try:
                client.delete(
                    f"{SONIOX_API_BASE_URL}/transcriptions/{transcription_id}",
                    timeout=request_timeout,
                )
            except requests.RequestException:
                pass
        if cleanup and file_id:
            try:
                client.delete(
                    f"{SONIOX_API_BASE_URL}/files/{file_id}", timeout=request_timeout
                )
            except requests.RequestException:
                pass


def _tokens_to_words(tokens: list[dict]) -> list[dict]:
    words: list[dict] = []
    punctuation = set(".,!?;:…-–—)]}»\"")
    for token in tokens:
        raw = str(token.get("text") or "")
        if not raw.strip() or token.get("start_ms") is None or token.get("end_ms") is None:
            continue
        text = raw.strip()
        speaker = str(token.get("speaker") or "unknown")
        start = round(float(token["start_ms"]) / 1000.0, 3)
        end = round(float(token["end_ms"]) / 1000.0, 3)
        confidence = token.get("confidence")
        probability = round(float(confidence), 4) if confidence is not None else None
        starts_word = bool(raw[:1].isspace())
        attach = bool(words) and (
            text[:1] in punctuation
            or (
                not starts_word
                and words[-1]["speaker"] == speaker
                and start - words[-1]["end"] <= 0.35
            )
        )
        if attach:
            previous = words[-1]
            previous["text"] = f"{previous['text']}{text}"
            previous["end"] = max(previous["end"], end)
            if probability is not None:
                values = previous.pop("_probabilities", [])
                values.append(probability)
                previous["_probabilities"] = values
                previous["probability"] = round(sum(values) / len(values), 4)
            continue
        words.append(
            {
                "start": start,
                "end": end,
                "text": text,
                "probability": probability,
                "speaker": speaker,
                "role": "unknown",
                "overlap": False,
                "speaker_confidence": None,
                "speaker_candidates": [],
                "attribution": "provider_diarization",
                "_probabilities": [probability] if probability is not None else [],
            }
        )
    for word in words:
        word.pop("_probabilities", None)
    return words


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    model: str = DEFAULT_MODEL,
    context: dict | None = None,
    language_hints: Iterable[str] = ("az",),
    language_hints_strict: bool = True,
    diarize: bool = True,
) -> dict:
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    words = _tokens_to_words(response.get("tokens", []))
    segments: list[dict] = []
    for word in words:
        if (
            not segments
            or segments[-1]["speaker"] != word["speaker"]
            or word["start"] - segments[-1]["end"] > 1.0
        ):
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "text": word["text"],
                    "speaker": word["speaker"],
                    "role": "unknown",
                    "words": [word],
                }
            )
        else:
            segment = segments[-1]
            segment["end"] = word["end"]
            segment["text"] = f"{segment['text']} {word['text']}"
            segment["words"].append(word)

    duration = float(profile.duration_sec)
    speakers = sorted({word["speaker"] for word in words if word["speaker"] != "unknown"})
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt",
        "source_id": file_source_id(audio),
        "provider": "soniox",
        "model": model,
        "model_family": "soniox-async",
        "audio": asdict(profile),
        "transcript": {
            "name": f"soniox-{model}",
            "model": model,
            "language": "az",
            "audio_duration_sec": duration,
            "speech_duration_sec": profile.vad_speech_sec,
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "text": str(response.get("text") or ""),
            "segments": segments,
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
            "word_timestamps_returned": bool(words),
            "speaker_labels_returned": bool(speakers),
            "native_roles_returned": False,
        },
        "configuration": soniox_configuration(
            language_hints=language_hints,
            language_hints_strict=language_hints_strict,
            diarize=diarize,
            context=context,
        ),
        "summary": {
            "status": "completed",
            "word_count": len(words),
            "speaker_ids": speakers,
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
    model: str = DEFAULT_MODEL,
    language_hints: Iterable[str] = ("az",),
    language_hints_strict: bool = True,
    diarize: bool = True,
    context: dict | None = None,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
) -> dict:
    language_hints = tuple(str(value) for value in language_hints if str(value))
    response, elapsed = transcribe(
        audio_path=audio_path,
        api_key=api_key,
        model=model,
        language_hints=language_hints,
        language_hints_strict=language_hints_strict,
        diarize=diarize,
        context=context,
        timeout_sec=timeout_sec,
        poll_interval_sec=poll_interval_sec,
    )
    result = normalize_response(
        response=response,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        model=model,
        context=context,
        language_hints=language_hints,
        language_hints_strict=language_hints_strict,
        diarize=diarize,
    )
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    language_hints: Iterable[str] = ("az",),
    language_hints_strict: bool = True,
    diarize: bool = True,
    context: dict | None = None,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 1.0,
    call_ids: set[str] | None = None,
) -> dict:
    language_hints = tuple(str(value) for value in language_hints if str(value))
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if not tasks:
        raise ValueError("No Soniox packet tasks were selected")

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, task in enumerate(tasks, start=1):
        result_path = destination / f"{task['call_id']}.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("source_id") != task["source_id"]:
                raise ValueError(f"Cached source mismatch for {task['call_id']}")
            try:
                validate_cached_configuration(
                    result,
                    model=model,
                    language_hints=language_hints,
                    language_hints_strict=language_hints_strict,
                    diarize=diarize,
                    context=context,
                )
            except ValueError as error:
                raise ValueError(
                    f"Cached configuration mismatch for {task['call_id']}: {error}"
                ) from error
        else:
            result = run(
                audio_path=task["audio_path"],
                output_path=result_path,
                api_key=api_key,
                model=model,
                language_hints=language_hints,
                language_hints_strict=language_hints_strict,
                diarize=diarize,
                context=context,
                timeout_sec=timeout_sec,
                poll_interval_sec=poll_interval_sec,
            )
        row = {"call_id": task["call_id"], **result["summary"]}
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] Soniox {task['call_id']}: "
            f"words={row['word_count']} speakers={len(row['speaker_ids'])}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "provider": "soniox",
        "model": model,
        "configuration": soniox_configuration(
            language_hints=language_hints,
            language_hints_strict=language_hints_strict,
            diarize=diarize,
            context=context,
        ),
        "call_count": len(rows),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "calls": rows,
        "accuracy_status": "awaiting_adjudicated_gold",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
