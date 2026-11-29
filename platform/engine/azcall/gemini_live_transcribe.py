from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Awaitable, Callable

from .audio import AudioInspector, pcm16_chunks
from .gemini_transcribe import content_id


DEFAULT_LIVE_MODEL = "gemini-3.5-transcribe-live"
DEFAULT_LIVE_LANGUAGE_CODES = ("az-AZ",)
DEDICATED_TRANSCRIBE_LIVE_MODELS = {"gemini-3.5-transcribe-live"}


def custom_vocabulary_fingerprint(custom_vocabulary: tuple[str, ...]) -> str:
    rendered = json.dumps(
        list(custom_vocabulary),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def validate_cached_live_configuration(
    result: dict,
    *,
    mode: str,
    language_codes: tuple[str, ...],
    custom_vocabulary: tuple[str, ...],
    chunk_ms: int,
    pace_audio: bool,
    response_modality: str = "text",
    translation_target_language_code: str | None = None,
    echo_target_language: bool = False,
) -> bool:
    """Validate cached Live output and backfill safe empty-vocabulary metadata."""
    capabilities = result.get("capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError("Cached Live result has no capabilities contract")
    if capabilities.get("mode") != mode:
        raise ValueError("Cached Live result mode mismatch")
    if capabilities.get("language_codes") != list(language_codes):
        raise ValueError("Cached Live result language-code mismatch")
    if capabilities.get("custom_vocabulary_count") != len(custom_vocabulary):
        raise ValueError("Cached Live result vocabulary-count mismatch")
    if capabilities.get("response_modality", "text") != response_modality:
        raise ValueError("Cached Live result response-modality mismatch")
    if capabilities.get("translation_target_language_code") != (
        translation_target_language_code
    ):
        raise ValueError("Cached Live result translation-target mismatch")
    if bool(capabilities.get("echo_target_language", False)) is not bool(
        echo_target_language
    ):
        raise ValueError("Cached Live result translation-echo mismatch")

    expected_fingerprint = custom_vocabulary_fingerprint(custom_vocabulary)
    observed_fingerprint = capabilities.get("custom_vocabulary_sha256")
    changed = False
    if observed_fingerprint is None and not custom_vocabulary:
        capabilities["custom_vocabulary_sha256"] = expected_fingerprint
        changed = True
    elif observed_fingerprint != expected_fingerprint:
        raise ValueError("Cached Live result vocabulary fingerprint mismatch")

    stream_audit = result.get("stream_audit")
    if not isinstance(stream_audit, dict):
        raise ValueError("Cached Live result has no stream audit")
    if stream_audit.get("chunk_ms") != chunk_ms:
        raise ValueError("Cached Live result chunk-size mismatch")
    if stream_audit.get("paced_realtime") is not pace_audio:
        raise ValueError("Cached Live result pacing mismatch")
    return changed


def enforce_text_only_evaluation_contract(result: dict) -> bool:
    """Remove fabricated timing/diarization evidence from a Live ASR result."""
    changed = False
    transcript = result.setdefault("transcript", {})
    if transcript.get("segments") != []:
        transcript["segments"] = []
        changed = True
    expected = {
        "source": "google_gemini_live_input_transcription",
        "text": True,
        "segment_roles": False,
        "time_alignment": False,
        "diarization": False,
    }
    if result.get("evaluation_capabilities") != expected:
        result["evaluation_capabilities"] = expected
        changed = True
    return changed


def live_transcription_profile(model: str) -> str:
    normalized = model.removeprefix("models/")
    return (
        "dedicated_transcribe_live"
        if normalized in DEDICATED_TRANSCRIBE_LIVE_MODELS
        else "generic_live_input_transcription"
    )


def build_live_connect_config(
    *,
    model: str,
    language_codes: tuple[str, ...],
    custom_vocabulary: tuple[str, ...],
    mode: str,
    response_modality: str,
    translation_target_language_code: str | None,
    echo_target_language: bool,
):
    from google.genai import types

    normalized_modality = response_modality.strip().lower()
    if normalized_modality not in {"text", "audio"}:
        raise ValueError("Live response modality must be text or audio")
    profile = live_transcription_profile(model)
    if profile == "dedicated_transcribe_live":
        input_transcription = types.AudioTranscriptionConfig(
            language_codes=list(language_codes),
            custom_vocabulary=list(custom_vocabulary) or None,
            mode=mode.upper(),
        )
    else:
        if custom_vocabulary:
            raise ValueError(
                "Generic Live input transcription does not accept custom vocabulary"
            )
        input_transcription = types.AudioTranscriptionConfig()

    translation_config = None
    output_transcription = None
    if translation_target_language_code:
        if normalized_modality != "audio":
            raise ValueError("Live translation requires AUDIO response modality")
        translation_config = types.TranslationConfig(
            target_language_code=translation_target_language_code,
            echo_target_language=echo_target_language,
        )
        output_transcription = types.AudioTranscriptionConfig()

    return types.LiveConnectConfig(
        response_modalities=[normalized_modality.upper()],
        input_audio_transcription=input_transcription,
        output_audio_transcription=output_transcription,
        translation_config=translation_config,
    )


def merge_final_fragment(fragments: list[str], raw_fragment: str) -> None:
    fragment = " ".join(str(raw_fragment).split())
    if not fragment:
        return
    if not fragments:
        fragments.append(fragment)
        return
    previous = fragments[-1]
    if fragment == previous or previous.startswith(fragment):
        return
    if fragment.startswith(previous):
        fragments[-1] = fragment
        return
    fragments.append(fragment)


def automatic_overall_timeout(
    *,
    streamed_duration_sec: float,
    pace_audio: bool,
    receive_timeout_sec: float,
) -> float:
    pacing_budget = streamed_duration_sec if pace_audio else 0.0
    return max(30.0, pacing_budget + 2 * receive_timeout_sec + 10.0)


async def _stream_transcribe(
    *,
    chunks: list[bytes],
    api_key: str,
    model: str,
    language_codes: tuple[str, ...],
    custom_vocabulary: tuple[str, ...],
    mode: str,
    chunk_ms: int,
    pace_audio: bool,
    receive_timeout_sec: float,
    response_modality: str,
    translation_target_language_code: str | None,
    echo_target_language: bool,
    client_factory: Callable | None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[str, dict]:
    if not api_key:
        raise ValueError("Gemini API key is required")
    if mode not in {"verbatim", "smart"}:
        raise ValueError("Gemini live mode must be verbatim or smart")
    if receive_timeout_sec <= 0:
        raise ValueError("Receive timeout must be positive")

    from google import genai
    from google.genai import types

    factory = client_factory or genai.Client
    client = factory(api_key=api_key)
    config = build_live_connect_config(
        model=model,
        language_codes=language_codes,
        custom_vocabulary=custom_vocabulary,
        mode=mode,
        response_modality=response_modality,
        translation_target_language_code=translation_target_language_code,
        echo_target_language=echo_target_language,
    )
    final_fragments: list[str] = []
    interim_count = 0
    message_count = 0
    completed_turn_count = 0
    output_audio_chunk_count = 0
    output_audio_bytes = 0
    sender_done = asyncio.Event()

    async with client.aio.live.connect(model=model, config=config) as session:
        async def send_audio() -> None:
            try:
                for chunk in chunks:
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=chunk,
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                    if pace_audio:
                        await sleep(chunk_ms / 1000.0)
                await session.send_realtime_input(audio_stream_end=True)
            finally:
                sender_done.set()

        async def receive_text() -> None:
            nonlocal interim_count, message_count, completed_turn_count
            nonlocal output_audio_chunk_count, output_audio_bytes
            while True:
                try:
                    async with asyncio.timeout(receive_timeout_sec):
                        async for response in session.receive():
                            message_count += 1
                            content = getattr(response, "server_content", None)
                            if content is None:
                                continue
                            interim = getattr(
                                content, "interim_input_transcription", None
                            )
                            if interim is not None and str(
                                getattr(interim, "text", "") or ""
                            ).strip():
                                interim_count += 1
                            final = getattr(content, "input_transcription", None)
                            if final is not None:
                                merge_final_fragment(
                                    final_fragments,
                                    str(getattr(final, "text", "") or ""),
                                )
                            if bool(getattr(content, "turn_complete", False)):
                                completed_turn_count += 1
                            model_turn = getattr(content, "model_turn", None)
                            for part in getattr(model_turn, "parts", None) or []:
                                inline = getattr(part, "inline_data", None)
                                data = getattr(inline, "data", None)
                                if isinstance(data, bytes):
                                    output_audio_chunk_count += 1
                                    output_audio_bytes += len(data)
                    if sender_done.is_set():
                        return
                except TimeoutError:
                    if sender_done.is_set():
                        return
                    continue

        await asyncio.gather(send_audio(), receive_text())

    return " ".join(final_fragments).strip(), {
        "final_fragment_count": len(final_fragments),
        "interim_update_count": interim_count,
        "server_message_count": message_count,
        "completed_turn_count": completed_turn_count,
        "discarded_output_audio_chunk_count": output_audio_chunk_count,
        "discarded_output_audio_bytes": output_audio_bytes,
    }


def transcribe(
    *,
    audio_path: str | Path,
    api_key: str,
    model: str = DEFAULT_LIVE_MODEL,
    language_codes: tuple[str, ...] = DEFAULT_LIVE_LANGUAGE_CODES,
    custom_vocabulary: tuple[str, ...] = (),
    mode: str = "verbatim",
    chunk_ms: int = 100,
    pace_audio: bool = True,
    receive_timeout_sec: float = 15.0,
    overall_timeout_sec: float | None = None,
    response_modality: str = "text",
    translation_target_language_code: str | None = None,
    echo_target_language: bool = False,
    client_factory: Callable | None = None,
) -> dict:
    path = Path(audio_path).resolve()
    profile = AudioInspector().inspect(path)
    chunks, streamed_duration = pcm16_chunks(path, chunk_ms=chunk_ms)
    resolved_overall_timeout = (
        float(overall_timeout_sec)
        if overall_timeout_sec is not None
        else automatic_overall_timeout(
            streamed_duration_sec=streamed_duration,
            pace_audio=pace_audio,
            receive_timeout_sec=receive_timeout_sec,
        )
    )
    if resolved_overall_timeout <= 0:
        raise ValueError("Overall timeout must be positive")
    started = time.time()
    text, stream_audit = asyncio.run(
        asyncio.wait_for(
            _stream_transcribe(
                chunks=chunks,
                api_key=api_key,
                model=model,
                language_codes=language_codes,
                custom_vocabulary=custom_vocabulary,
                mode=mode,
                chunk_ms=chunk_ms,
                pace_audio=pace_audio,
                receive_timeout_sec=receive_timeout_sec,
                response_modality=response_modality,
                translation_target_language_code=translation_target_language_code,
                echo_target_language=echo_target_language,
                client_factory=client_factory,
            ),
            timeout=resolved_overall_timeout,
        )
    )
    elapsed = time.time() - started
    result = {
        "schema_version": 1,
        "source_id": content_id(path),
        "provider": "google_gemini_live_api",
        "model": model,
        "model_family": (
            "google-gemini-transcribe-live"
            if live_transcription_profile(model) == "dedicated_transcribe_live"
            else (
                "google-gemini-live-translate"
                if translation_target_language_code
                else "google-gemini-live-input-transcription"
            )
        ),
        "audio": {
            "path": str(path),
            "duration_sec": profile.duration_sec,
            "sample_rate_hz": profile.sample_rate_hz,
            "channels": profile.channels,
            "codec": profile.codec,
            "container": profile.container,
        },
        "text": text,
        "transcript": {
            "language": "aze",
            "text": text,
            "audio_duration_sec": profile.duration_sec,
            "elapsed_sec": round(elapsed, 3),
            "segments": [],
        },
        "diarization": {"turns": [], "overlap_intervals": []},
        "role_mapping": {},
        "capabilities": {
            "mode": mode,
            "language_codes": list(language_codes),
            "custom_vocabulary_count": len(custom_vocabulary),
            "custom_vocabulary_sha256": custom_vocabulary_fingerprint(
                custom_vocabulary
            ),
            "word_timestamps_returned": False,
            "speaker_labels_returned": False,
            "live_streaming": True,
            "response_modality": response_modality,
            "transcription_profile": live_transcription_profile(model),
            "translation_target_language_code": translation_target_language_code,
            "echo_target_language": echo_target_language,
            "output_audio_retained": False,
        },
        "stream_audit": {
            "chunk_ms": chunk_ms,
            "chunk_count": len(chunks),
            "streamed_duration_sec": round(streamed_duration, 3),
            "paced_realtime": pace_audio,
            "overall_timeout_sec": round(resolved_overall_timeout, 3),
            **stream_audit,
        },
        "summary": {
            "status": "completed",
            "word_count": len(text.split()),
            "elapsed_sec": round(elapsed, 3),
            "accuracy_status": "awaiting_human_reference",
        },
    }
    enforce_text_only_evaluation_contract(result)
    return result
