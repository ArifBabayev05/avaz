from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from .audio import AudioInspector


DEFAULT_MODEL = "gemini-3.5-transcribe"
DEFAULT_LANGUAGE_CODES = ("az-AZ",)


def custom_vocabulary_fingerprint(custom_vocabulary: tuple[str, ...]) -> str:
    rendered = json.dumps(
        list(custom_vocabulary),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def validate_cached_transcribe_configuration(
    result: dict,
    *,
    model: str,
    mode: str,
    language_codes: tuple[str, ...],
    custom_vocabulary: tuple[str, ...],
    diarize: bool,
    word_timestamps: bool,
) -> bool:
    if result.get("model") != model:
        raise ValueError("Cached Gemini model mismatch")
    capabilities = result.get("capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError("Cached Gemini result has no capabilities contract")
    expected = {
        "mode": mode,
        "language_codes": list(language_codes),
        "custom_vocabulary_count": len(custom_vocabulary),
        "speaker_diarization_requested": diarize,
        "word_timestamps_requested": word_timestamps,
    }
    for name, value in expected.items():
        if capabilities.get(name) != value:
            raise ValueError(f"Cached Gemini {name} mismatch")
    expected_fingerprint = custom_vocabulary_fingerprint(custom_vocabulary)
    observed_fingerprint = capabilities.get("custom_vocabulary_sha256")
    if observed_fingerprint is None and not custom_vocabulary:
        capabilities["custom_vocabulary_sha256"] = expected_fingerprint
        return True
    if observed_fingerprint != expected_fingerprint:
        raise ValueError("Cached Gemini vocabulary fingerprint mismatch")
    return False


def content_id(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def generation_config(
    *,
    mode: str = "verbatim",
    language_codes: tuple[str, ...] = DEFAULT_LANGUAGE_CODES,
    custom_vocabulary: tuple[str, ...] = (),
    diarize: bool = False,
    word_timestamps: bool = False,
) -> dict:
    if mode not in {"verbatim", "smart"}:
        raise ValueError("Gemini transcription mode must be verbatim or smart")
    if mode == "smart" and (diarize or word_timestamps):
        raise ValueError("Gemini smart mode does not support diarization or timestamps")
    # The current Interactions API rejects this combination even though an older
    # documentation example showed it. Keep the contract explicit and fail before
    # uploading private audio.
    if custom_vocabulary and (diarize or word_timestamps):
        incompatible = "diarization" if diarize else "timestamps"
        raise ValueError(
            f"Gemini custom vocabulary is incompatible with {incompatible}"
        )

    transcription: dict = {"language_codes": list(language_codes)}
    if custom_vocabulary:
        transcription["custom_vocabulary"] = list(custom_vocabulary)
    if mode == "smart":
        transcription["mode"] = "smart"
    else:
        rendered_mode: dict = {"type": "verbatim"}
        if diarize:
            rendered_mode["diarization_mode"] = "speaker"
        if word_timestamps:
            rendered_mode["timestamp_granularities"] = ["word"]
        transcription["mode"] = rendered_mode
    return {"transcription_config": transcription}


def _seconds(value: object) -> float | None:
    if value is None:
        return None
    raw = str(value).strip()
    if raw.endswith("s"):
        raw = raw[:-1]
    try:
        return round(float(raw), 3)
    except ValueError:
        return None


def extract_word_annotations(interaction: object) -> list[dict]:
    annotations: list[dict] = []
    speaker_ids: dict[str, int] = {}
    for step in getattr(interaction, "steps", []) or []:
        for content in getattr(step, "content", []) or []:
            for item in getattr(content, "annotations", []) or []:
                if str(getattr(item, "type", "")) != "word_info":
                    continue
                text = str(getattr(item, "text", ""))
                start = _seconds(getattr(item, "start_offset", None))
                end = _seconds(getattr(item, "end_offset", None))
                raw_speaker = str(getattr(item, "speaker", "") or "").strip()
                if raw_speaker and raw_speaker not in speaker_ids:
                    speaker_ids[raw_speaker] = len(speaker_ids)
                word = {
                    "text": text,
                    "start": start,
                    "end": end,
                    "provider_speaker": raw_speaker or None,
                    "speaker": speaker_ids.get(raw_speaker) if raw_speaker else None,
                }
                annotations.append(word)
    return annotations


def _repair_word_timestamps(
    words: list[dict], *, audio_duration_sec: float
) -> int:
    """Fail closed on non-monotonic provider offsets.

    Gemini occasionally returns a truncated offset inside an otherwise
    monotonic word stream (for example ``1s`` between ``8.4s`` and ``9.6s``).
    Keep the provider value for audit, but clamp the working interval so role
    transfer and segment construction never receive a backwards timestamp.
    """
    repaired = 0
    previous_end = 0.0
    duration = max(0.0, float(audio_duration_sec))
    for word in words:
        start = word.get("start")
        end = word.get("end")
        if start is None or end is None:
            continue
        original_start = float(start)
        original_end = float(end)
        start = min(max(original_start, 0.0), duration)
        end = min(max(original_end, 0.0), duration)
        if start < previous_end:
            start = previous_end
        if end < start:
            end = start
        if start != original_start or end != original_end:
            word["timestamp_repair"] = {
                "original_start": original_start,
                "original_end": original_end,
                "reason": "non_monotonic_provider_offset",
            }
            repaired += 1
        word["start"] = round(start, 3)
        word["end"] = round(end, 3)
        previous_end = max(previous_end, end)
    return repaired


def _segments_from_words(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    active: list[dict] = []
    active_speaker: int | None = None

    def flush() -> None:
        nonlocal active, active_speaker
        if not active:
            return
        starts = [float(word["start"]) for word in active if word.get("start") is not None]
        ends = [float(word["end"]) for word in active if word.get("end") is not None]
        segment = {
            "start": min(starts) if starts else 0.0,
            "end": max(ends) if ends else (min(starts) if starts else 0.0),
            "text": " ".join(str(word.get("text", "")).strip() for word in active).strip(),
            "speaker": active_speaker,
            "words": list(active),
        }
        segments.append(segment)
        active = []
        active_speaker = None

    for word in words:
        speaker = word.get("speaker")
        previous_end = active[-1].get("end") if active else None
        current_start = word.get("start")
        large_gap = (
            previous_end is not None
            and current_start is not None
            and float(current_start) - float(previous_end) > 1.0
        )
        if active and (speaker != active_speaker or large_gap):
            flush()
        if not active:
            active_speaker = speaker
        active.append(word)
    flush()
    return segments


def _diarization_from_segments(segments: list[dict], sample_rate: int) -> dict:
    turns = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "speaker": segment["speaker"],
        }
        for segment in segments
        if segment.get("speaker") is not None and segment["end"] > segment["start"]
    ]
    durations: dict[str, float] = {}
    for turn in turns:
        key = str(turn["speaker"])
        durations[key] = durations.get(key, 0.0) + float(turn["end"]) - float(turn["start"])
    return {
        "sample_rate_hz": sample_rate,
        "turns": turns,
        "speaker_durations_sec": {
            speaker: round(duration, 3) for speaker, duration in durations.items()
        },
        "overlap_intervals": [],
        "overlap_duration_sec": 0.0,
        "strategy": "gemini_3_5_transcribe_native_speaker_diarization",
    }


def normalize_interaction(
    *,
    interaction: object,
    audio_path: str | Path,
    model: str,
    mode: str,
    language_codes: tuple[str, ...],
    custom_vocabulary: tuple[str, ...],
    diarize: bool,
    word_timestamps: bool,
    elapsed_sec: float,
) -> dict:
    path = Path(audio_path)
    profile = AudioInspector().inspect(path)
    text = str(getattr(interaction, "output_text", "") or "").strip()
    words = extract_word_annotations(interaction)
    repaired_timestamp_count = _repair_word_timestamps(
        words, audio_duration_sec=profile.duration_sec
    )
    segments = _segments_from_words(words)
    if not segments and text:
        segments = [
            {
                "start": 0.0,
                "end": profile.duration_sec,
                "text": text,
                "speaker": None,
                "words": [],
            }
        ]
    transcript_text = text or " ".join(segment["text"] for segment in segments).strip()
    speaker_count = len(
        {word["speaker"] for word in words if word.get("speaker") is not None}
    )
    timestamp_count = sum(
        word.get("start") is not None and word.get("end") is not None for word in words
    )
    return {
        "schema_version": 1,
        "source_id": content_id(path),
        "provider": "google_gemini_api",
        "model": model,
        "model_family": "google-gemini-transcribe",
        "audio": {
            "path": str(path),
            "duration_sec": profile.duration_sec,
            "sample_rate_hz": profile.sample_rate_hz,
            "channels": profile.channels,
            "codec": profile.codec,
            "container": profile.container,
        },
        "transcript": {
            "language": "aze",
            "text": transcript_text,
            "audio_duration_sec": profile.duration_sec,
            "elapsed_sec": round(elapsed_sec, 3),
            "segments": segments,
        },
        "diarization": _diarization_from_segments(segments, profile.sample_rate_hz),
        "role_mapping": {},
        "capabilities": {
            "mode": mode,
            "language_codes": list(language_codes),
            "language_auto_detection": not language_codes,
            "custom_vocabulary_count": len(custom_vocabulary),
            "custom_vocabulary_sha256": custom_vocabulary_fingerprint(
                custom_vocabulary
            ),
            "word_timestamps_requested": word_timestamps,
            "word_timestamps_returned": timestamp_count > 0,
            "word_timestamp_count": timestamp_count,
            "word_timestamp_repair_count": repaired_timestamp_count,
            "speaker_diarization_requested": diarize,
            "speaker_labels_returned": speaker_count > 0,
            "speaker_count": speaker_count,
        },
        "summary": {
            "status": "completed",
            "word_count": len(words) if words else len(transcript_text.split()),
            "elapsed_sec": round(elapsed_sec, 3),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    mode: str = "verbatim",
    language_codes: tuple[str, ...] = DEFAULT_LANGUAGE_CODES,
    custom_vocabulary: tuple[str, ...] = (),
    diarize: bool = False,
    word_timestamps: bool = False,
    client_factory: Callable | None = None,
) -> dict:
    if not api_key:
        raise ValueError("Gemini API key is required")
    config = generation_config(
        mode=mode,
        language_codes=language_codes,
        custom_vocabulary=custom_vocabulary,
        diarize=diarize,
        word_timestamps=word_timestamps,
    )
    if client_factory is None:
        from google import genai

        client_factory = genai.Client
    client = client_factory(api_key=api_key)
    uploaded = client.files.upload(file=Path(audio_path))
    started = time.time()
    try:
        interaction = client.interactions.create(
            model=model,
            input=[
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type,
                }
            ],
            generation_config=config,
        )
        return normalize_interaction(
            interaction=interaction,
            audio_path=audio_path,
            model=model,
            mode=mode,
            language_codes=language_codes,
            custom_vocabulary=custom_vocabulary,
            diarize=diarize,
            word_timestamps=word_timestamps,
            elapsed_sec=time.time() - started,
        )
    finally:
        client.files.delete(name=uploaded.name)
