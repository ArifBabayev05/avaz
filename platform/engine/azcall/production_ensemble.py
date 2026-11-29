from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import time
import urllib.error
import wave
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

import numpy as np
from requests import RequestException

from .audio import AudioInspector, decode_audio
from .chunked_stt import (
    CHUNKED_TEXT_STRATEGY_VERSION,
    build_chunked_text_result,
    plan_audio_chunks,
    write_audio_chunk,
)
from .elevenlabs_stt import normalize_response as normalize_elevenlabs_response
from .elevenlabs_stt import transcribe as transcribe_elevenlabs
from .ensemble_stt import TEXT_ENSEMBLE_STRATEGY_VERSION, build_ensemble
from .evaluation import evaluation_words, numeric_entities
from .family_medoid import FamilyMedoidCandidate, select_family_medoid
from .gemini_audio_adjudicator import adjudicate as adjudicate_with_gemini_audio
from .gemini_transcribe import DEFAULT_MODEL as DEFAULT_GEMINI_TRANSCRIBE_MODEL
from .gemini_transcribe import content_id as audio_content_id
from .gemini_transcribe import transcribe as transcribe_with_gemini
from .hybrid_stt import (
    HYBRID_ROLE_ALIGNMENT_VERSION,
    exclude_system_segments,
    fuse_chunked_results,
    fuse_results,
    fuse_role_aware_results,
    map_provider_speaker_roles,
    merge_local_diarization,
    merge_verified_local_roles,
)
from .role_sequence_transfer import transfer_role_sequence
from .openrouter_audio_chat import (
    ProviderContentFilteredError,
    parse_role_aware_response,
    transcribe as transcribe_audio_chat,
)
from .openrouter_stt import load_env_value
from .openrouter_stt import transcribe as transcribe_openrouter_stt
from .numeric_disagreement_router import route_numeric_disagreement
from .quality import normalized_words
from .rover import (
    anchor_numeric_tokens,
    align_token_confidences,
    fuse as rover_fuse,
    fuse_confidence_weighted,
    restore_consensus_clock_tokens,
    select_aligned_tokens,
)
from .role_audit import (
    apply_consensus,
    apply_global_speaker_role_consistency,
    apply_guarded_speaker_role_propagation,
    audit_ambiguous_roles,
    audit_roles,
)
from .soniox_stt import DEFAULT_MODEL as DEFAULT_SONIOX_MODEL
from .soniox_stt import normalize_response as normalize_soniox_response
from .soniox_stt import transcribe as transcribe_soniox
from .sortformer_diarization import (
    SortformerDiarizer,
    apply_guarded_candidate as apply_guarded_sortformer_candidate,
)
from .transcript_adjudicator import result_text
from .validated_candidate_selector import (
    CASCADE_STRATEGY_VERSION as VALIDATED_CASCADE_STRATEGY_VERSION,
    STRATEGY_VERSION as VALIDATED_SELECTOR_STRATEGY_VERSION,
    select_semantic_cascade,
    select_validated_candidate,
)


MAX_PROVIDER_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_PROVIDER_TRANSCRIPT_WORD_LIMIT = 48

VALIDATED_SELECTOR_DOMAIN_VOCABULARY = (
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
    "zəmanət",
)


def _validate_provider_transcript_density(
    result: dict, *, duration_sec: float
) -> dict:
    word_count = len(normalized_words(result_text(result)))
    maximum = max(
        MIN_PROVIDER_TRANSCRIPT_WORD_LIMIT,
        math.ceil(
            max(0.0, float(duration_sec))
            * MAX_PROVIDER_TRANSCRIPT_WORDS_PER_AUDIO_SECOND
        ),
    )
    if word_count > maximum:
        raise ValueError(
            "Provider transcript density exceeded the fail-closed limit: "
            f"{word_count} words for {float(duration_sec):.3f}s audio; "
            f"maximum {maximum}"
        )
    return result


DEFAULT_AUDIO_CHAT_MODELS: tuple[str, ...] = ()
DEFAULT_STT_MODELS: tuple[str, ...] = ("google/chirp-3",)
DEFAULT_ROLE_AWARE_AUDIO_MODELS = (
    "google/gemini-3.7-flash",
    "google/gemini-3.5-flash",
    "google/gemini-3.1-pro-preview",
)
DEFAULT_CHUNKED_TEXT_MODEL = "google/gemini-3.5-flash"
DEFAULT_ROLE_AUDIT_MODELS = (
    "openai/gpt-5.4-nano",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash-lite",
)
DEFAULT_CONTEXT_ROLE_MODELS = (
    "openai/gpt-5.4-nano",
    "google/gemini-3.1-flash-lite",
)
PRODUCTION_ROVER_STRATEGY_VERSION = (
    "cross-validated-confidence-rover-six-provider-selector-system-guard-v4"
)
NUMERIC_ANCHOR_SHADOW_STRATEGY_VERSION = (
    "soniox-non-decreasing-numeric-anchor-shadow-v1"
)
ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION = (
    "gemini37-production-medoid-acoustic-numeric-guard-v2"
)
DEFAULT_ACOUSTIC_ADJUDICATOR_MODEL = "gemini-3.7-flash"
DEFAULT_VALIDATED_SELECTOR_LEVEL_MODEL = "google/gemini-3.7-flash"
PRODUCTION_ROVER_MODELS = (
    "google/gemini-3.7-flash",
    "google/gemini-3.5-flash",
    DEFAULT_SONIOX_MODEL,
    "scribe_v2",
)
PRODUCTION_ROVER_WEIGHTS = (1.0, 1.2, 1.2, 1.2)
PRODUCTION_ROVER_CONFIDENCE = {
    "default_confidence": 0.75,
    "confidence_floor": 0.3,
    "confidence_exponent": 2.0,
    "null_confidence": 1.0,
}
PRODUCTION_SELECTOR_MODELS = (
    "google/gemini-3.7-flash",
    "google/gemini-3.5-flash",
    DEFAULT_SONIOX_MODEL,
    "scribe_v2",
    "google/gemini-3.1-pro-preview",
    "google/chirp-3",
)
PRODUCTION_SELECTOR_WEIGHTS = (
    0.262322,
    0.283865,
    0.249222,
    0.188117,
    0.305084,
    0.122123,
)
PRODUCTION_SELECTOR_CURRENT_BIAS = 0.269834
PRODUCTION_SELECTOR_NULL_BIAS = -0.007192
GUARDED_PAIRWISE_STRATEGY_VERSION = "guarded-scribe-soniox-local-timing-v1"
GUARDED_PAIRWISE_WEIGHTS = (1.0, 1.0)
GUARDED_PAIRWISE_CONFIDENCE = {
    "default_confidence": 0.75,
    "confidence_floor": 0.2,
    "confidence_exponent": 1.0,
    "null_confidence": 0.5,
}
MEASURED_ROUTE_READY_STATUSES = {
    "ready",
    "ready_with_guarded_provider_fallback",
}


@dataclass(slots=True)
class ProductionEnsembleConfig:
    openrouter_api_key: str = field(repr=False)
    elevenlabs_api_key: str = field(repr=False)
    gemini_api_key: str = field(repr=False, default="")
    acoustic_adjudicator_enabled: bool = False
    acoustic_adjudicator_model: str = DEFAULT_ACOUSTIC_ADJUDICATOR_MODEL
    validated_selector_enabled: bool = False
    validated_selector_transcribe_model: str = DEFAULT_GEMINI_TRANSCRIBE_MODEL
    validated_selector_level_model: str = DEFAULT_VALIDATED_SELECTOR_LEVEL_MODEL
    soniox_api_key: str = field(repr=False, default="")
    soniox_enabled: bool = False
    soniox_model: str = DEFAULT_SONIOX_MODEL
    soniox_language_hints: tuple[str, ...] = ("az",)
    audio_chat_models: tuple[str, ...] = DEFAULT_AUDIO_CHAT_MODELS
    stt_models: tuple[str, ...] = DEFAULT_STT_MODELS
    role_aware_audio_models: tuple[str, ...] = DEFAULT_ROLE_AWARE_AUDIO_MODELS
    role_audit_models: tuple[str, ...] = DEFAULT_ROLE_AUDIT_MODELS
    context_role_models: tuple[str, ...] = DEFAULT_CONTEXT_ROLE_MODELS
    chunked_text_enabled: bool = False
    chunked_text_model: str = DEFAULT_CHUNKED_TEXT_MODEL
    chunk_target_sec: float = 24.0
    chunk_overlap_sec: float = 2.5
    chunk_boundary_search_sec: float = 1.5
    chunk_workers: int = 3
    language: str = "az"
    elevenlabs_language: str = "aze"
    elevenlabs_model: str = "scribe_v2"
    elevenlabs_text_only: bool = True
    elevenlabs_diarization_threshold: float = 0.1
    keyterms: tuple[str, ...] = ()
    include_local_text_candidate: bool = False
    rover_enabled: bool = True
    require_measured_route: bool = False
    guarded_pairwise_fallback_enabled: bool = False
    guarded_pairwise_min_agreement: float = 0.85
    exclude_system_prompts: bool = True
    min_text_confidence: float = 0.82
    min_role_confidence: float = 0.8
    min_context_role_confidence: float = 0.9
    timeout_sec: float = 240.0
    max_audio_chat_tokens: int = 8192
    max_provider_attempts: int = 3
    retry_backoff_sec: float = 2.0
    sortformer_enabled: bool = False
    sortformer_model_path: str = "/models/diarization/sortformer-v2.1.nemo"
    sortformer_onset: float = 0.45
    sortformer_offset: float = 0.45
    sortformer_conservative_onset: float = 0.55
    sortformer_conservative_offset: float = 0.45
    sortformer_recovery_onset: float = 0.35
    sortformer_recovery_offset: float = 0.25
    sortformer_min_speech_coverage: float = 0.5
    sortformer_min_second_speaker_share: float = 0.15

    def __post_init__(self) -> None:
        if not self.openrouter_api_key or not self.elevenlabs_api_key:
            raise ValueError("Production ensemble API keys are required")
        if self.soniox_enabled and not self.soniox_api_key:
            raise ValueError("Soniox API key is required when Soniox is enabled")
        if self.acoustic_adjudicator_enabled and not self.gemini_api_key:
            raise ValueError(
                "Gemini API key is required when the acoustic adjudicator is enabled"
            )
        if self.acoustic_adjudicator_enabled and not self.soniox_enabled:
            raise ValueError(
                "The acoustic adjudicator requires Soniox timing and transcript evidence"
            )
        if self.validated_selector_enabled and not self.acoustic_adjudicator_enabled:
            raise ValueError(
                "The validated selector requires the acoustic adjudicator"
            )
        if self.require_measured_route:
            configured_models = {
                *self.audio_chat_models,
                *self.stt_models,
                *self.role_aware_audio_models,
                self.elevenlabs_model,
            }
            if self.soniox_enabled:
                configured_models.add(self.soniox_model)
            missing = [
                model for model in PRODUCTION_ROVER_MODELS if model not in configured_models
            ]
            if missing:
                raise ValueError(
                    "Measured production route is missing configured models: "
                    + ", ".join(missing)
                )
            if not self.elevenlabs_text_only or not self.rover_enabled:
                raise ValueError(
                    "Measured production route requires ElevenLabs text-only mode "
                    "and ROVER"
                )
        if len(set(self.role_audit_models)) < 3:
            raise ValueError("At least three distinct role-audit models are required")
        if len(set(self.context_role_models)) < 2:
            raise ValueError("At least two distinct context-role models are required")
        if not (
            self.audio_chat_models
            or self.stt_models
            or self.role_aware_audio_models
            or self.chunked_text_enabled
            or self.soniox_enabled
        ):
            raise ValueError("At least one cloud transcription model is required")
        if not 0.0 <= self.min_text_confidence <= 1.0:
            raise ValueError("min_text_confidence must be between zero and one")
        if not 0.0 <= self.min_role_confidence <= 1.0:
            raise ValueError("min_role_confidence must be between zero and one")
        if not 0.0 <= self.min_context_role_confidence <= 1.0:
            raise ValueError("min_context_role_confidence must be between zero and one")
        if not 0.0 <= self.guarded_pairwise_min_agreement <= 1.0:
            raise ValueError(
                "guarded_pairwise_min_agreement must be between zero and one"
            )
        if self.max_provider_attempts <= 0:
            raise ValueError("max_provider_attempts must be positive")
        if self.retry_backoff_sec < 0:
            raise ValueError("retry_backoff_sec cannot be negative")
        if not 0.0 <= self.sortformer_min_speech_coverage <= 1.0:
            raise ValueError(
                "sortformer_min_speech_coverage must be between zero and one"
            )
        if not 0.0 <= self.sortformer_min_second_speaker_share <= 1.0:
            raise ValueError(
                "sortformer_min_second_speaker_share must be between zero and one"
            )
        for name, value in (
            ("sortformer_onset", self.sortformer_onset),
            ("sortformer_offset", self.sortformer_offset),
            ("sortformer_conservative_onset", self.sortformer_conservative_onset),
            ("sortformer_conservative_offset", self.sortformer_conservative_offset),
            ("sortformer_recovery_onset", self.sortformer_recovery_onset),
            ("sortformer_recovery_offset", self.sortformer_recovery_offset),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        if self.sortformer_offset > self.sortformer_onset:
            raise ValueError("sortformer_offset cannot exceed sortformer_onset")
        if self.sortformer_conservative_offset > self.sortformer_conservative_onset:
            raise ValueError(
                "sortformer_conservative_offset cannot exceed "
                "sortformer_conservative_onset"
            )
        if self.sortformer_recovery_offset > self.sortformer_recovery_onset:
            raise ValueError(
                "sortformer_recovery_offset cannot exceed "
                "sortformer_recovery_onset"
            )
        if self.chunked_text_enabled and not self.chunked_text_model.strip():
            raise ValueError("chunked_text_model is required")
        if self.chunk_target_sec <= 0:
            raise ValueError("chunk_target_sec must be positive")
        if not 0 <= self.chunk_overlap_sec < self.chunk_target_sec / 2:
            raise ValueError(
                "chunk_overlap_sec must be non-negative and less than half a chunk"
            )
        if self.chunk_boundary_search_sec < 0:
            raise ValueError("chunk_boundary_search_sec cannot be negative")
        if self.chunk_workers <= 0:
            raise ValueError("chunk_workers must be positive")


def _setting(name: str, env_file: str | Path | None = None) -> str | None:
    return load_env_value(name, env_file)


def _csv_env(
    name: str,
    default: tuple[str, ...],
    env_file: str | Path | None = None,
) -> tuple[str, ...]:
    raw = _setting(name, env_file)
    if raw is None:
        return default
    values = tuple(value.strip() for value in raw.split(",") if value.strip())
    if not values:
        raise RuntimeError(f"{name} cannot be empty")
    return values


def production_ensemble_config_from_env(
    env_file: str | Path | None = None,
) -> ProductionEnsembleConfig | None:
    enabled = (_setting("AZCALL_CLOUD_ENSEMBLE_ENABLED", env_file) or "false").lower()
    if enabled != "true":
        return None
    openrouter_key = (_setting("OPENROUTER_API_KEY", env_file) or "").strip()
    elevenlabs_key = (_setting("ELEVENLABS_API_KEY", env_file) or "").strip()
    gemini_key = (_setting("GEMINI_API_KEY", env_file) or "").strip()
    soniox_key = (_setting("SONIOX_API_KEY", env_file) or "").strip()
    if not openrouter_key or not elevenlabs_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY and ELEVENLABS_API_KEY are required when "
            "AZCALL_CLOUD_ENSEMBLE_ENABLED=true"
        )
    return ProductionEnsembleConfig(
        openrouter_api_key=openrouter_key,
        elevenlabs_api_key=elevenlabs_key,
        gemini_api_key=gemini_key,
        acoustic_adjudicator_enabled=(
            bool(gemini_key)
            and (
                _setting("AZCALL_GEMINI_ACOUSTIC_ADJUDICATOR_ENABLED", env_file)
                or "true"
            ).lower()
            == "true"
        ),
        acoustic_adjudicator_model=(
            _setting("AZCALL_GEMINI_ACOUSTIC_ADJUDICATOR_MODEL", env_file)
            or DEFAULT_ACOUSTIC_ADJUDICATOR_MODEL
        ).strip(),
        validated_selector_enabled=(
            bool(gemini_key)
            and (
                _setting("AZCALL_VALIDATED_SELECTOR_ENABLED", env_file) or "false"
            ).lower()
            == "true"
        ),
        validated_selector_transcribe_model=(
            _setting("AZCALL_VALIDATED_SELECTOR_TRANSCRIBE_MODEL", env_file)
            or DEFAULT_GEMINI_TRANSCRIBE_MODEL
        ).strip(),
        validated_selector_level_model=(
            _setting("AZCALL_VALIDATED_SELECTOR_LEVEL_MODEL", env_file)
            or DEFAULT_VALIDATED_SELECTOR_LEVEL_MODEL
        ).strip(),
        soniox_api_key=soniox_key,
        soniox_enabled=(
            _setting("AZCALL_SONIOX_ENABLED", env_file)
            or ("true" if soniox_key else "false")
        ).lower()
        == "true",
        soniox_model=(
            _setting("AZCALL_SONIOX_MODEL", env_file) or DEFAULT_SONIOX_MODEL
        ).strip(),
        soniox_language_hints=_csv_env(
            "AZCALL_SONIOX_LANGUAGE_HINTS", ("az",), env_file
        ),
        audio_chat_models=_csv_env(
            "AZCALL_ENSEMBLE_AUDIO_MODELS",
            DEFAULT_AUDIO_CHAT_MODELS,
            env_file,
        ),
        stt_models=_csv_env(
            "AZCALL_ENSEMBLE_STT_MODELS",
            DEFAULT_STT_MODELS,
            env_file,
        ),
        role_aware_audio_models=_csv_env(
            "AZCALL_ROLE_AWARE_AUDIO_MODELS",
            DEFAULT_ROLE_AWARE_AUDIO_MODELS,
            env_file,
        ),
        role_audit_models=_csv_env(
            "AZCALL_ROLE_AUDIT_MODELS",
            DEFAULT_ROLE_AUDIT_MODELS,
            env_file,
        ),
        context_role_models=_csv_env(
            "AZCALL_CONTEXT_ROLE_MODELS",
            DEFAULT_CONTEXT_ROLE_MODELS,
            env_file,
        ),
        chunked_text_enabled=(
            _setting("AZCALL_CHUNKED_TEXT_ENABLED", env_file) or "false"
        ).lower()
        == "true",
        chunked_text_model=(
            _setting("AZCALL_CHUNKED_TEXT_MODEL", env_file)
            or DEFAULT_CHUNKED_TEXT_MODEL
        ).strip(),
        chunk_target_sec=float(
            _setting("AZCALL_CHUNK_TARGET_SEC", env_file) or "24"
        ),
        chunk_overlap_sec=float(
            _setting("AZCALL_CHUNK_OVERLAP_SEC", env_file) or "2.5"
        ),
        chunk_boundary_search_sec=float(
            _setting("AZCALL_CHUNK_BOUNDARY_SEARCH_SEC", env_file) or "1.5"
        ),
        chunk_workers=int(_setting("AZCALL_CHUNK_WORKERS", env_file) or "3"),
        keyterms=_csv_env("AZCALL_ELEVENLABS_KEYTERMS", (), env_file),
        elevenlabs_text_only=(
            _setting("AZCALL_ELEVENLABS_TEXT_ONLY", env_file) or "true"
        ).lower()
        == "true",
        include_local_text_candidate=(
            _setting("AZCALL_ENSEMBLE_INCLUDE_LOCAL_TEXT", env_file) or "false"
        ).lower()
        == "true",
        rover_enabled=(
            _setting("AZCALL_ROVER_ENABLED", env_file) or "true"
        ).lower()
        == "true",
        require_measured_route=(
            _setting("AZCALL_REQUIRE_MEASURED_ROUTE", env_file) or "true"
        ).lower()
        == "true",
        guarded_pairwise_fallback_enabled=(
            _setting("AZCALL_GUARDED_PAIRWISE_FALLBACK_ENABLED", env_file)
            or "false"
        ).lower()
        == "true",
        guarded_pairwise_min_agreement=float(
            _setting("AZCALL_GUARDED_PAIRWISE_MIN_AGREEMENT", env_file)
            or "0.85"
        ),
        exclude_system_prompts=(
            _setting("AZCALL_EXCLUDE_SYSTEM_PROMPTS", env_file) or "true"
        ).lower()
        == "true",
        min_text_confidence=float(
            _setting("AZCALL_ENSEMBLE_MIN_TEXT_CONFIDENCE", env_file) or "0.82"
        ),
        min_role_confidence=float(
            _setting("AZCALL_ROLE_AUDIT_MIN_CONFIDENCE", env_file) or "0.8"
        ),
        min_context_role_confidence=float(
            _setting("AZCALL_CONTEXT_ROLE_MIN_CONFIDENCE", env_file) or "0.9"
        ),
        timeout_sec=float(_setting("AZCALL_CLOUD_TIMEOUT_SEC", env_file) or "240"),
        max_provider_attempts=int(
            _setting("AZCALL_CLOUD_MAX_ATTEMPTS", env_file) or "3"
        ),
        retry_backoff_sec=float(
            _setting("AZCALL_CLOUD_RETRY_BACKOFF_SEC", env_file) or "2"
        ),
        sortformer_enabled=(
            _setting("AZCALL_SORTFORMER_ENABLED", env_file) or "false"
        ).lower()
        == "true",
        sortformer_model_path=(
            _setting("AZCALL_SORTFORMER_MODEL", env_file)
            or "/models/diarization/sortformer-v2.1.nemo"
        ).strip(),
        sortformer_onset=float(
            _setting("AZCALL_SORTFORMER_ONSET", env_file) or "0.45"
        ),
        sortformer_offset=float(
            _setting("AZCALL_SORTFORMER_OFFSET", env_file) or "0.45"
        ),
        sortformer_conservative_onset=float(
            _setting("AZCALL_SORTFORMER_CONSERVATIVE_ONSET", env_file) or "0.55"
        ),
        sortformer_conservative_offset=float(
            _setting("AZCALL_SORTFORMER_CONSERVATIVE_OFFSET", env_file) or "0.45"
        ),
        sortformer_recovery_onset=float(
            _setting("AZCALL_SORTFORMER_RECOVERY_ONSET", env_file) or "0.35"
        ),
        sortformer_recovery_offset=float(
            _setting("AZCALL_SORTFORMER_RECOVERY_OFFSET", env_file) or "0.25"
        ),
        sortformer_min_speech_coverage=float(
            _setting("AZCALL_SORTFORMER_MIN_SPEECH_COVERAGE", env_file) or "0.5"
        ),
        sortformer_min_second_speaker_share=float(
            _setting("AZCALL_SORTFORMER_MIN_SECOND_SPEAKER_SHARE", env_file)
            or "0.15"
        ),
    )


def write_normalized_wav(source: str | Path, destination: str | Path) -> Path:
    decoded = decode_audio(source)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(decoded.channels)
        output.setsampwidth(2)
        output.setframerate(decoded.sample_rate)
        output.writeframes(decoded.samples.astype("<i2", copy=False).tobytes())
    return target


def write_level_normalized_wav(
    source: str | Path,
    destination: str | Path,
    *,
    percentile: float = 99.5,
    target_peak: float = 0.72,
) -> Path:
    """Write the validated DC-removed, robust-peak-normalized audio variant."""
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100]")
    if not 0.0 < target_peak <= 1.0:
        raise ValueError("target_peak must be in (0, 1]")
    decoded = decode_audio(source)
    samples = decoded.samples.astype(np.float32)
    centered = samples - float(np.mean(samples))
    robust_peak = float(np.percentile(np.abs(centered), percentile))
    if robust_peak > 0.0:
        centered *= target_peak * 32767.0 / robust_peak
    rendered = np.clip(np.rint(centered), -32768, 32767).astype("<i2")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(decoded.channels)
        output.setsampwidth(2)
        output.setframerate(decoded.sample_rate)
        output.writeframes(rendered.tobytes())
    return target


def safe_configuration(config: ProductionEnsembleConfig) -> dict:
    return {
        "text_ensemble_strategy": TEXT_ENSEMBLE_STRATEGY_VERSION,
        "role_alignment_strategy": HYBRID_ROLE_ALIGNMENT_VERSION,
        "audio_chat_models": list(config.audio_chat_models),
        "stt_models": list(config.stt_models),
        "role_aware_audio_models": list(config.role_aware_audio_models),
        "role_audit_models": list(config.role_audit_models),
        "context_role_models": list(config.context_role_models),
        "acoustic_adjudicator_enabled": config.acoustic_adjudicator_enabled,
        "acoustic_adjudicator_model": config.acoustic_adjudicator_model,
        "acoustic_adjudicator_strategy": ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION,
        "validated_selector_enabled": config.validated_selector_enabled,
        "validated_selector_strategy": VALIDATED_SELECTOR_STRATEGY_VERSION,
        "validated_selector_cascade_strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
        "validated_selector_cascade_enabled": config.validated_selector_enabled,
        "validated_selector_domain_vocabulary_count": len(
            VALIDATED_SELECTOR_DOMAIN_VOCABULARY
        ),
        "validated_selector_diarized_timestamps_enabled": (
            config.validated_selector_enabled
        ),
        "validated_selector_transcribe_model": (
            config.validated_selector_transcribe_model
        ),
        "validated_selector_level_model": config.validated_selector_level_model,
        "soniox_enabled": config.soniox_enabled,
        "soniox_model": config.soniox_model,
        "soniox_language_hints": list(config.soniox_language_hints),
        "soniox_context_enabled": False,
        "chunked_text_enabled": config.chunked_text_enabled,
        "chunked_text_strategy": CHUNKED_TEXT_STRATEGY_VERSION,
        "chunked_text_model": config.chunked_text_model,
        "chunk_target_sec": config.chunk_target_sec,
        "chunk_overlap_sec": config.chunk_overlap_sec,
        "chunk_boundary_search_sec": config.chunk_boundary_search_sec,
        "chunk_workers": config.chunk_workers,
        "elevenlabs_model": config.elevenlabs_model,
        "elevenlabs_text_only": config.elevenlabs_text_only,
        "elevenlabs_diarization_threshold": config.elevenlabs_diarization_threshold,
        "keyterm_count": len(config.keyterms),
        "include_local_text_candidate": config.include_local_text_candidate,
        "rover_enabled": config.rover_enabled,
        "require_measured_route": config.require_measured_route,
        "guarded_pairwise_fallback_enabled": (
            config.guarded_pairwise_fallback_enabled
        ),
        "guarded_pairwise_min_agreement": (
            config.guarded_pairwise_min_agreement
        ),
        "guarded_pairwise_strategy": GUARDED_PAIRWISE_STRATEGY_VERSION,
        "rover_strategy": PRODUCTION_ROVER_STRATEGY_VERSION,
        "selector_models": list(PRODUCTION_SELECTOR_MODELS),
        "selector_gap_insertions": False,
        "selector_protect_numeric": True,
        "exclude_system_prompts": config.exclude_system_prompts,
        "min_text_confidence": config.min_text_confidence,
        "min_role_confidence": config.min_role_confidence,
        "min_context_role_confidence": config.min_context_role_confidence,
        "max_provider_attempts": config.max_provider_attempts,
        "sortformer_enabled": config.sortformer_enabled,
        "sortformer_model_path": config.sortformer_model_path,
        "sortformer_onset": config.sortformer_onset,
        "sortformer_offset": config.sortformer_offset,
        "sortformer_conservative_onset": config.sortformer_conservative_onset,
        "sortformer_conservative_offset": config.sortformer_conservative_offset,
        "sortformer_recovery_onset": config.sortformer_recovery_onset,
        "sortformer_recovery_offset": config.sortformer_recovery_offset,
        "sortformer_min_speech_coverage": (
            config.sortformer_min_speech_coverage
        ),
        "sortformer_min_second_speaker_share": (
            config.sortformer_min_second_speaker_share
        ),
    }


def configuration_digest(config: ProductionEnsembleConfig) -> str:
    payload = json.dumps(
        safe_configuration(config), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _text_result(
    *,
    source_id: str,
    model: str,
    model_family: str,
    text: str,
    duration_sec: float,
    elapsed_sec: float,
    usage: dict,
) -> dict:
    transcript = text.strip()
    if not transcript:
        raise ValueError(f"{model} returned an empty transcript")
    return {
        "schema_version": 1,
        "source_id": source_id,
        "provider": "cloud_ensemble_candidate",
        "model": model,
        "model_family": model_family,
        "transcript": {
            "language": "aze",
            "text": transcript,
            "audio_duration_sec": duration_sec,
            "elapsed_sec": round(elapsed_sec, 3),
            "real_time_factor": round(elapsed_sec / max(duration_sec, 1e-9), 4),
            "segments": [],
        },
        "usage": usage,
        "summary": {
            "status": "completed",
            "word_count": len(normalized_words(transcript)),
            "elapsed_sec": round(elapsed_sec, 3),
            "cost": usage.get("cost"),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def _local_text_candidate(local_result: dict) -> dict | None:
    text = result_text(local_result).strip()
    critical = any(
        finding.get("severity") == "critical"
        for finding in local_result.get("quality", {}).get("findings", [])
    )
    if not text or critical:
        return None
    candidate = copy.deepcopy(local_result)
    raw_model = str(candidate.get("transcript", {}).get("model") or "azerbaijani")
    local_model = Path(raw_model.replace("\\", "/")).name or "azerbaijani"
    candidate["provider"] = "local"
    candidate["model"] = f"local/{local_model}"
    candidate["model_family"] = "whisper"
    candidate.setdefault("transcript", {})["text"] = text
    return candidate


def _provider_failure_detail(error: Exception) -> dict[str, str]:
    """Return a privacy-safe, actionable provider failure category."""
    if isinstance(error, ProviderContentFilteredError):
        return {
            "error_code": "PROVIDER_CONTENT_FILTERED",
            "remedy": (
                "The provider abstained under its safety policy; use the "
                "validated redundant-provider fallback."
            ),
        }
    message = str(error).lower()
    if "http 402" in message or "requires at least" in message:
        return {
            "error_code": "PROVIDER_CREDIT_REQUIRED",
            "remedy": "Provider account balance or key spend limit must be raised.",
        }
    if "http 401" in message or "http 403" in message:
        return {
            "error_code": "PROVIDER_AUTHORIZATION_FAILED",
            "remedy": "Check the provider API key and its model permissions.",
        }
    if "http 429" in message:
        return {
            "error_code": "PROVIDER_RATE_LIMITED",
            "remedy": "Retry after the provider rate limit window clears.",
        }
    if "timed out" in message or "timeout" in message:
        return {
            "error_code": "PROVIDER_TIMEOUT",
            "remedy": "Retry the provider or use the guarded fallback route.",
        }
    if "http 404" in message or "not found" in message:
        return {
            "error_code": "PROVIDER_MODEL_UNAVAILABLE",
            "remedy": "Select a currently available provider model.",
        }
    return {"error_code": "PROVIDER_REQUEST_FAILED"}


def _runtime_ensemble_evidence(
    *,
    local_score: object,
    local_metrics: object,
    measured_route: dict,
    role_assignment_confidence: object,
) -> tuple[float | None, dict]:
    """Blend local call evidence with independent production-route evidence.

    The result is still estimated confidence, never a human-Gold accuracy claim.
    Cached legacy results without component evidence retain their original score.
    """
    metrics = copy.deepcopy(local_metrics) if isinstance(local_metrics, dict) else {}
    if not isinstance(local_score, (int, float)):
        return None, metrics
    if not isinstance(metrics.get("confidence_components"), dict):
        return float(local_score), metrics

    required = {
        str(model) for model in measured_route.get("required_text_models", [])
    }
    completed = {
        str(model) for model in measured_route.get("completed_text_models", [])
    }
    if required:
        route_coverage = len(required & completed) / len(required)
    else:
        route_coverage = 1.0 if measured_route.get("status") == "ready" else 0.0
    role_score = (
        max(0.0, min(1.0, float(role_assignment_confidence)))
        if isinstance(role_assignment_confidence, (int, float))
        else 0.0
    )
    score = max(
        0.0,
        min(
            1.0,
            0.85 * float(local_score)
            + 0.10 * route_coverage
            + 0.05 * role_score,
        ),
    )
    metrics["ensemble_evidence"] = {
        "local_call_evidence": round(float(local_score), 4),
        "measured_route_coverage": round(route_coverage, 4),
        "role_assignment_consensus": round(role_score, 4),
        "kind": "runtime_evidence_not_human_gold_accuracy",
    }
    return round(score, 4), metrics


def _result_token_confidences(result: dict) -> tuple[list[float | None], bool]:
    word_confidences = []
    has_reported_confidence = False
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            probability = word.get("probability")
            confidence = float(probability) if probability is not None else None
            has_reported_confidence = has_reported_confidence or confidence is not None
            word_confidences.append((str(word.get("text", "")), confidence))
    aligned, _exact = align_token_confidences(result_text(result), word_confidences)
    return aligned, has_reported_confidence


def _production_rover_candidate(*, text_results: list[dict]) -> dict | None:
    by_model = {
        str(result.get("model", "")): result
        for result in text_results
        if str(result.get("model", ""))
    }
    if any(model not in by_model for model in PRODUCTION_ROVER_MODELS):
        return None
    candidates = [by_model[model] for model in PRODUCTION_ROVER_MODELS]
    source_ids = {str(candidate.get("source_id", "")) for candidate in candidates}
    if len(source_ids) != 1 or not next(iter(source_ids)):
        raise ValueError("ROVER candidates must refer to the same audio")
    texts = [result_text(candidate) for candidate in candidates]
    confidence_rows = []
    has_reported_confidence = False
    for candidate in candidates:
        confidences, reported = _result_token_confidences(candidate)
        confidence_rows.append(confidences)
        has_reported_confidence = has_reported_confidence or reported
    if has_reported_confidence:
        anchor_tokens = fuse_confidence_weighted(
            texts,
            confidence_rows,
            weights=PRODUCTION_ROVER_WEIGHTS,
            primary_index=0,
            **PRODUCTION_ROVER_CONFIDENCE,
        )
        anchor_strategy = "confidence_weighted"
    else:
        anchor_tokens = rover_fuse(
            texts,
            weights=PRODUCTION_ROVER_WEIGHTS,
            primary_index=0,
        )
        anchor_strategy = "weighted_fallback_without_provider_confidence"
    anchor_text = " ".join(token.text for token in anchor_tokens)
    selector_available = all(model in by_model for model in PRODUCTION_SELECTOR_MODELS)
    if selector_available:
        selector_candidates = [by_model[model] for model in PRODUCTION_SELECTOR_MODELS]
        selector_texts = [result_text(candidate) for candidate in selector_candidates]
        tokens = select_aligned_tokens(
            anchor_text,
            selector_texts,
            weights=PRODUCTION_SELECTOR_WEIGHTS,
            current_bias=PRODUCTION_SELECTOR_CURRENT_BIAS,
            null_bias=PRODUCTION_SELECTOR_NULL_BIAS,
            protect_numeric=True,
        )
        clock_support = 4
        tokens = restore_consensus_clock_tokens(
            tokens,
            selector_texts,
            min_support=clock_support,
        )
    else:
        tokens = anchor_tokens
        clock_support = 3
        tokens = restore_consensus_clock_tokens(
            tokens,
            texts,
            min_support=clock_support,
        )
    text = " ".join(token.text for token in tokens)
    numeric_anchor_tokens = anchor_numeric_tokens(
        text,
        result_text(by_model[DEFAULT_SONIOX_MODEL]),
        require_non_decreasing_numeric_coverage=True,
    )
    numeric_anchor_text = " ".join(token.text for token in numeric_anchor_tokens)
    return {
        "schema_version": 1,
        "benchmark_type": "anchored_word_level_rover",
        "source_id": next(iter(source_ids)),
        "provider": "local_rover",
        "model": f"local/{PRODUCTION_ROVER_STRATEGY_VERSION}",
        "candidate_models": list(PRODUCTION_ROVER_MODELS),
        "configuration": {
            "primary_index": 0,
            "weights": list(PRODUCTION_ROVER_WEIGHTS),
            "anchor_strategy": anchor_strategy,
            "confidence_parameters": dict(PRODUCTION_ROVER_CONFIDENCE),
            "selector_enabled": selector_available,
            "selector_models": list(PRODUCTION_SELECTOR_MODELS),
            "selector_weights": list(PRODUCTION_SELECTOR_WEIGHTS),
            "selector_current_bias": PRODUCTION_SELECTOR_CURRENT_BIAS,
            "selector_null_bias": PRODUCTION_SELECTOR_NULL_BIAS,
            "selector_gap_insertions": False,
            "selector_protect_numeric": True,
            "clock_format_min_support": clock_support,
        },
        "numeric_anchor_shadow": {
            "strategy": NUMERIC_ANCHOR_SHADOW_STRATEGY_VERSION,
            "status": "shadow_only_pending_independent_gold",
            "selected": False,
            "source_model": DEFAULT_SONIOX_MODEL,
            "changed": evaluation_words(numeric_anchor_text) != evaluation_words(text),
            "text": numeric_anchor_text,
            "word_count": len(numeric_anchor_tokens),
        },
        "transcript": {"language": "aze", "text": text, "segments": []},
        "summary": {"status": "completed", "word_count": len(tokens)},
    }


def _guarded_pairwise_candidate(
    *,
    scribe_result: dict,
    soniox_result: dict,
    local_result: dict,
    minimum_agreement: float,
) -> tuple[dict | None, dict]:
    """Fuse Scribe and Soniox only when independent safety gates pass.

    The threshold and confidence parameters were fixed on a public validation
    packet, then checked without retuning on a separate public test split. The
    local transcript remains the fallback for disagreement or detected overlap.
    """
    source_ids = {
        str(result.get("source_id") or "")
        for result in (scribe_result, soniox_result, local_result)
    }
    if len(source_ids) != 1 or not next(iter(source_ids)):
        raise ValueError("Guarded pairwise candidates must refer to the same audio")
    scribe_text = result_text(scribe_result).strip()
    soniox_text = result_text(soniox_result).strip()
    scribe_words = normalized_words(scribe_text)
    soniox_words = normalized_words(soniox_text)
    agreement = (
        SequenceMatcher(None, scribe_words, soniox_words, autojunk=False).ratio()
        if scribe_words and soniox_words
        else 0.0
    )
    overlap_duration = float(
        local_result.get("diarization", {}).get("overlap_duration_sec") or 0.0
    )
    gate = {
        "strategy": GUARDED_PAIRWISE_STRATEGY_VERSION,
        "provider_agreement": round(agreement, 4),
        "minimum_provider_agreement": minimum_agreement,
        "local_overlap_duration_sec": round(overlap_duration, 3),
        "requires_zero_local_overlap": True,
        "validation_status": "public_validation_and_held_out_test_no_regressions",
    }
    rejection_reasons: list[str] = []
    if agreement < minimum_agreement:
        rejection_reasons.append("provider_disagreement")
    if overlap_duration > 0:
        rejection_reasons.append("local_overlap_detected")
    if rejection_reasons:
        return None, {
            **gate,
            "status": "rejected",
            "rejection_reasons": rejection_reasons,
        }

    texts = [scribe_text, soniox_text]
    confidence_rows: list[list[float | None]] = []
    for result in (scribe_result, soniox_result):
        confidences, _reported = _result_token_confidences(result)
        confidence_rows.append(confidences)
    tokens = fuse_confidence_weighted(
        texts,
        confidence_rows,
        weights=GUARDED_PAIRWISE_WEIGHTS,
        primary_index=0,
        **GUARDED_PAIRWISE_CONFIDENCE,
    )
    text = " ".join(token.text for token in tokens)
    candidate = {
        "schema_version": 1,
        "benchmark_type": "guarded_pairwise_cloud_text",
        "source_id": next(iter(source_ids)),
        "provider": "guarded_pairwise_cloud",
        "model": f"local/{GUARDED_PAIRWISE_STRATEGY_VERSION}",
        "candidate_models": [
            str(scribe_result.get("model") or "scribe_v2"),
            str(soniox_result.get("model") or DEFAULT_SONIOX_MODEL),
        ],
        "configuration": {
            "primary_index": 0,
            "weights": list(GUARDED_PAIRWISE_WEIGHTS),
            "confidence_parameters": dict(GUARDED_PAIRWISE_CONFIDENCE),
            "gate": gate,
        },
        "transcript": {"language": "aze", "text": text, "segments": []},
        "summary": {"status": "completed", "word_count": len(tokens)},
    }
    return candidate, {**gate, "status": "accepted", "rejection_reasons": []}


def _acoustic_medoid_candidate(
    *, production_result: dict, soniox_result: dict, scribe_result: dict
) -> tuple[dict, dict]:
    """Build the exact Gold-free medoid used by the validated acoustic shadow."""
    source_ids = {
        str(result.get("source_id") or "")
        for result in (production_result, soniox_result, scribe_result)
    }
    if len(source_ids) != 1 or not next(iter(source_ids)):
        raise ValueError("Acoustic medoid candidates must refer to the same audio")
    candidates = (
        FamilyMedoidCandidate(
            "production", "production", result_text(production_result)
        ),
        FamilyMedoidCandidate("soniox", "soniox", result_text(soniox_result)),
        FamilyMedoidCandidate(
            "scribe", "elevenlabs", result_text(scribe_result)
        ),
    )
    selected, scores = select_family_medoid(candidates)
    payloads = {
        "production": production_result,
        "soniox": soniox_result,
        "scribe": scribe_result,
    }
    medoid = transfer_role_sequence(
        text_result=payloads[selected.name],
        role_result=production_result,
    )
    medoid["benchmark_type"] = "production_family_balanced_acoustic_medoid"
    medoid["provider"] = "local_family_medoid"
    medoid["model"] = "local/family-balanced-medoid-v1"
    medoid["family_medoid"] = {
        "selected_candidate": selected.name,
        "selected_family": selected.family,
        "scores": scores,
        "candidate_order": [candidate.name for candidate in candidates],
        "gold_used": False,
    }
    return medoid, medoid["family_medoid"]


def _acoustic_selection_gate(
    *, production_result: dict, acoustic_result: dict, soniox_result: dict
) -> dict:
    """Select acoustic text only for a supported numeric-sequence correction.

    The direct audio pass is valuable on amounts, product numbers and phone
    digits, but may also transcribe speech that the fixed Gold policy marks as
    unintelligible. This Gold-free runtime gate retains the measured anchor
    unless the audio pass changes the numeric sequence. It also rejects an
    unsupported adjacent duplicate when production and Soniox agree that the
    repeated number is absent.
    """

    def sequence(result: dict) -> list[str]:
        return numeric_entities(evaluation_words(result_text(result)))

    def collapse_adjacent(values: list[str]) -> list[str]:
        collapsed: list[str] = []
        for value in values:
            if not collapsed or collapsed[-1] != value:
                collapsed.append(value)
        return collapsed

    production = sequence(production_result)
    acoustic = sequence(acoustic_result)
    soniox = sequence(soniox_result)
    numeric_changed = acoustic != production
    unsupported_duplicate_extension = (
        len(acoustic) > len(production)
        and collapse_adjacent(acoustic) == production
        and soniox == production
    )
    selected = numeric_changed and not unsupported_duplicate_extension
    reasons: list[str] = []
    if not numeric_changed:
        reasons.append("NO_NUMERIC_SEQUENCE_CHANGE")
    if unsupported_duplicate_extension:
        reasons.append("UNSUPPORTED_ADJACENT_NUMERIC_DUPLICATE")
    return {
        "strategy": "numeric-change-with-duplicate-consensus-guard-v1",
        "selected": selected,
        "production_numeric_count": len(production),
        "acoustic_numeric_count": len(acoustic),
        "soniox_numeric_count": len(soniox),
        "numeric_sequence_changed": numeric_changed,
        "unsupported_duplicate_extension": unsupported_duplicate_extension,
        "rejection_reasons": reasons,
        "gold_used": False,
    }


def _with_source_id(result: dict, source_id: str) -> dict:
    rendered = copy.deepcopy(result)
    rendered["source_id"] = source_id
    return rendered


def _measured_route_readiness(
    *,
    text_results: list[dict],
    timing_result: dict | None,
    selection: dict,
    failures: list[dict] | None = None,
    acoustic_adjudicator_required: bool = False,
    acoustic_adjudication: dict | None = None,
    validated_selector_required: bool = False,
    validated_selector: dict | None = None,
) -> dict:
    completed_models = {
        str(result.get("model", ""))
        for result in text_results
        if str(result.get("model", ""))
    }
    missing_models = [
        model for model in PRODUCTION_ROVER_MODELS if model not in completed_models
    ]
    timing_model = (
        str(timing_result.get("model", "")) if timing_result is not None else None
    )
    selection_status = str(selection.get("selection_status") or "")
    rover_applied = selection_status in {
        "cross_validated_token_selector",
        "cross_validated_word_level_rover",
    }
    acoustic_status = str((acoustic_adjudication or {}).get("status") or "")
    acoustic_adjudicator_completed = (
        not acoustic_adjudicator_required
        or acoustic_status in {"selected", "completed_baseline_retained"}
    )
    acoustic_adjudicator_selected = acoustic_status == "selected"
    validated_selector_status = str((validated_selector or {}).get("status") or "")
    validated_selector_completed = (
        not validated_selector_required
        or validated_selector_status
        in {"selected", "anchor_retained", "unsafe_edit_fallback"}
    )
    ready = (
        not missing_models
        and timing_model == DEFAULT_SONIOX_MODEL
        and rover_applied
        and acoustic_adjudicator_completed
        and validated_selector_completed
    )
    provider_failures = failures or []
    safety_abstention_models = {
        str(failure.get("model") or "")
        for failure in provider_failures
        if failure.get("stage") == "role_aware_audio"
        and failure.get("error_code") == "PROVIDER_CONTENT_FILTERED"
    }
    fallback_gate = selection.get("gate", {})
    guarded_provider_fallback = (
        len(missing_models) == 1
        and set(missing_models) == safety_abstention_models
        and len(provider_failures) == 1
        and timing_model == DEFAULT_SONIOX_MODEL
        and selection_status == "guarded_pairwise_cloud_fallback"
        and fallback_gate.get("status") == "accepted"
        and acoustic_adjudicator_completed
        and validated_selector_completed
    )
    status = (
        "ready"
        if ready
        else "ready_with_guarded_provider_fallback"
        if guarded_provider_fallback
        else "degraded"
    )
    return {
        "status": status,
        "required_text_models": list(PRODUCTION_ROVER_MODELS),
        "completed_text_models": [
            model for model in PRODUCTION_ROVER_MODELS if model in completed_models
        ],
        "missing_text_models": missing_models,
        "required_timing_model": DEFAULT_SONIOX_MODEL,
        "completed_timing_model": timing_model,
        "rover_applied": rover_applied,
        "guarded_provider_fallback_applied": guarded_provider_fallback,
        "acoustic_adjudicator_required": acoustic_adjudicator_required,
        "acoustic_adjudicator_completed": acoustic_adjudicator_completed,
        "acoustic_adjudicator_selected": acoustic_adjudicator_selected,
        "validated_selector_required": validated_selector_required,
        "validated_selector_completed": validated_selector_completed,
        "validated_selector_status": validated_selector_status or "disabled",
        "provider_abstention_models": sorted(safety_abstention_models),
    }


def _uncalibrated_text_review_regions(result: dict) -> list[dict]:
    regions: list[dict] = []
    for index, segment in enumerate(
        result.get("transcript", {}).get("segments", []), start=1
    ):
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        words = list(segment.get("words", []))
        regions.append(
            {
                "region_id": f"uncalibrated-{index:04d}",
                "start": round(start, 3),
                "end": round(end, 3),
                "timing_source": "selected_transcript_segment",
                "status": "unresolved",
                "reason": "no_representative_gold_auto_accept_threshold",
                "contains_digits": any(
                    any(character.isdigit() for character in str(word.get("text", "")))
                    for word in words
                ),
            }
        )
    return regions


class ProductionEnsembleEnhancer:
    def __init__(
        self,
        config: ProductionEnsembleConfig,
        *,
        audio_chat_transcriber: Callable = transcribe_audio_chat,
        stt_transcriber: Callable = transcribe_openrouter_stt,
        elevenlabs_transcriber: Callable = transcribe_elevenlabs,
        soniox_transcriber: Callable = transcribe_soniox,
        role_auditor: Callable = audit_roles,
        context_role_auditor: Callable = audit_ambiguous_roles,
        acoustic_adjudicator: Callable = adjudicate_with_gemini_audio,
        gemini_transcriber: Callable = transcribe_with_gemini,
        sortformer_diarizer: Callable | None = None,
    ) -> None:
        self.config = config
        self.audio_chat_transcriber = audio_chat_transcriber
        self.stt_transcriber = stt_transcriber
        self.elevenlabs_transcriber = elevenlabs_transcriber
        self.soniox_transcriber = soniox_transcriber
        self.role_auditor = role_auditor
        self.context_role_auditor = context_role_auditor
        self.acoustic_adjudicator = acoustic_adjudicator
        self.gemini_transcriber = gemini_transcriber
        self.sortformer_diarizer = sortformer_diarizer
        if self.config.sortformer_enabled and self.sortformer_diarizer is None:
            self.sortformer_diarizer = SortformerDiarizer(
                self.config.sortformer_model_path,
                onset=self.config.sortformer_onset,
                offset=self.config.sortformer_offset,
                conservative_onset=self.config.sortformer_conservative_onset,
                conservative_offset=self.config.sortformer_conservative_offset,
                recovery_onset=self.config.sortformer_recovery_onset,
                recovery_offset=self.config.sortformer_recovery_offset,
            )

    def _run_acoustic_adjudicator(
        self,
        *,
        audio_path: Path,
        source_id: str,
        production_result: dict,
        soniox_result: dict,
        scribe_result: dict,
    ) -> tuple[dict, dict, dict[str, dict]]:
        medoid, medoid_evidence = _acoustic_medoid_candidate(
            production_result=production_result,
            soniox_result=soniox_result,
            scribe_result=scribe_result,
        )
        with tempfile.TemporaryDirectory(prefix="azcall-acoustic-adjudicator-") as temporary:
            normalized_path = write_normalized_wav(
                audio_path, Path(temporary) / "input.wav"
            )
            normalized_source_id = audio_content_id(normalized_path)
            normalized_production = _with_source_id(
                production_result, normalized_source_id
            )
            normalized_medoid = _with_source_id(medoid, normalized_source_id)
            normalized_soniox = _with_source_id(soniox_result, normalized_source_id)
            normalized_scribe = _with_source_id(scribe_result, normalized_source_id)
            verbatim = self._with_retry(
                lambda: self.acoustic_adjudicator(
                    audio_path=normalized_path,
                    api_key=self.config.gemini_api_key,
                    first=normalized_production,
                    second=normalized_medoid,
                    model=self.config.acoustic_adjudicator_model,
                    prompt_version="conservative-verbatim-v1",
                    audio_transport="inline",
                    timeout_sec=self.config.timeout_sec,
                )
            )
            selection_gate = _acoustic_selection_gate(
                production_result=normalized_production,
                acoustic_result=verbatim,
                soniox_result=normalized_soniox,
            )
            validation = {
                "call_count": 26,
                "reference_words": 601,
                "text_accuracy": 0.7354,
                "speaker_attributed_accuracy": 0.7255,
                "numeric_entity_accuracy": 0.8987,
                "clip_wins": 3,
                "clip_ties": 23,
                "clip_losses": 0,
                "harmed_source_group_count": 0,
                "production_text_accuracy": 0.7088,
                "production_speaker_attributed_accuracy": 0.6955,
                "production_numeric_entity_accuracy": 0.7215,
                "unguarded_shadow_text_accuracy": 0.7388,
                "unguarded_shadow_speaker_attributed_accuracy": 0.7371,
                "unguarded_shadow_numeric_entity_accuracy": 0.8861,
            }
            role_evidence: dict | None = None
            if selection_gate["selected"] or self.config.validated_selector_enabled:
                role_evidence = self._with_retry(
                    lambda: self.acoustic_adjudicator(
                        audio_path=normalized_path,
                        api_key=self.config.gemini_api_key,
                        first=normalized_production,
                        second=normalized_medoid,
                        model=self.config.acoustic_adjudicator_model,
                        prompt_version="conservative-multi-evidence-v3",
                        audio_transport="inline",
                        timeout_sec=self.config.timeout_sec,
                        additional_candidates=(
                            normalized_soniox,
                            normalized_scribe,
                            verbatim,
                        ),
                    )
                )
            if not selection_gate["selected"]:
                evidence = {
                    "status": "completed_baseline_retained",
                    "strategy": ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION,
                    "model": self.config.acoustic_adjudicator_model,
                    "text_prompt": "conservative-verbatim-v1",
                    "role_prompt": (
                        "conservative-multi-evidence-v3"
                        if role_evidence is not None
                        else None
                    ),
                    "pass_count": 2 if role_evidence is not None else 1,
                    "medoid": medoid_evidence,
                    "selection_gate": selection_gate,
                    "gold_used": False,
                    "representative_validation": validation,
                }
                retained = copy.deepcopy(production_result)
                retained["acoustic_adjudication"] = evidence
                if role_evidence is None:
                    return retained, evidence, {}
                verbatim["source_id"] = source_id
                role_evidence["source_id"] = source_id
                numeric_candidate, _numeric_decision = route_numeric_disagreement(
                    baseline=production_result,
                    audio_judge=verbatim,
                )
                candidates = {
                    "production": copy.deepcopy(production_result),
                    "c1": copy.deepcopy(verbatim),
                    "c9": numeric_candidate,
                    "c10": copy.deepcopy(scribe_result),
                    "c11": copy.deepcopy(soniox_result),
                    "c13": _with_source_id(medoid, source_id),
                    "c4": copy.deepcopy(role_evidence),
                }
                return retained, evidence, candidates
            if role_evidence is None:
                raise RuntimeError("Acoustic role evidence was not produced")
        verbatim["source_id"] = source_id
        role_evidence["source_id"] = source_id
        selected = transfer_role_sequence(
            text_result=verbatim,
            role_result=role_evidence,
        )
        enhanced = fuse_role_aware_results(
            role_aware_result=selected,
            timing_result=soniox_result,
        )
        evidence = {
            "status": "selected",
            "strategy": ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION,
            "model": self.config.acoustic_adjudicator_model,
            "text_prompt": "conservative-verbatim-v1",
            "role_prompt": "conservative-multi-evidence-v3",
            "pass_count": 2,
            "medoid": medoid_evidence,
            "selection_gate": selection_gate,
            "gold_used": False,
            "representative_validation": validation,
        }
        enhanced["acoustic_adjudication"] = evidence
        numeric_candidate, _numeric_decision = route_numeric_disagreement(
            baseline=production_result,
            audio_judge=verbatim,
        )
        candidates = {
            "production": copy.deepcopy(production_result),
            "c1": copy.deepcopy(verbatim),
            "c9": numeric_candidate,
            "c10": copy.deepcopy(scribe_result),
            "c11": copy.deepcopy(soniox_result),
            "c13": _with_source_id(medoid, source_id),
            "c4": copy.deepcopy(role_evidence),
        }
        return enhanced, evidence, candidates

    @staticmethod
    def _retryable(error: Exception) -> bool:
        if isinstance(error, ValueError):
            message = str(error).lower()
            return "response has no transcript text" in message
        if isinstance(
            error,
            (urllib.error.URLError, RequestException, TimeoutError, OSError),
        ):
            return True
        if isinstance(error, RuntimeError):
            message = str(error).lower()
            return any(
                marker in message
                for marker in ("http 429", "http 5", "timed out", "timeout")
            )
        return False

    def _with_retry(self, operation: Callable[[], object]) -> object:
        for attempt in range(1, self.config.max_provider_attempts + 1):
            try:
                return operation()
            except Exception as error:
                if attempt == self.config.max_provider_attempts or not self._retryable(error):
                    raise
                time.sleep(self.config.retry_backoff_sec * attempt)
        raise RuntimeError("Provider retry loop terminated unexpectedly")

    def _gemini_transcribe_candidate(
        self,
        audio_path: Path,
        source_id: str,
        *,
        custom_vocabulary: tuple[str, ...] = (),
        diarize: bool = False,
        word_timestamps: bool = False,
    ) -> dict:
        result = self._with_retry(
            lambda: self.gemini_transcriber(
                audio_path=audio_path,
                api_key=self.config.gemini_api_key,
                model=self.config.validated_selector_transcribe_model,
                mode="verbatim",
                language_codes=("az-AZ",),
                custom_vocabulary=custom_vocabulary,
                diarize=diarize,
                word_timestamps=word_timestamps,
            )
        )
        rendered = copy.deepcopy(result)
        rendered["source_id"] = source_id
        return rendered

    def _gemini_transcribe_candidate_after(
        self,
        dependency: Future,
        audio_path: Path,
        source_id: str,
        *,
        custom_vocabulary: tuple[str, ...] = (),
        diarize: bool = False,
        word_timestamps: bool = False,
    ) -> dict:
        # Preserve the already validated v0.6.3 request's quota priority. Extra
        # cascade views start only after the base Gemini transcript succeeds.
        dependency.result()
        return self._gemini_transcribe_candidate(
            audio_path,
            source_id,
            custom_vocabulary=custom_vocabulary,
            diarize=diarize,
            word_timestamps=word_timestamps,
        )

    def _audio_chat_candidate(
        self, audio_path: Path, source_id: str, duration_sec: float, model: str
    ) -> dict:
        response, text, elapsed = self._with_retry(
            lambda: self.audio_chat_transcriber(
                audio_path=audio_path,
                model=model,
                api_key=self.config.openrouter_api_key,
                timeout_sec=self.config.timeout_sec,
                max_tokens=self.config.max_audio_chat_tokens,
            )
        )
        family = "google-gemini" if model.startswith("google/gemini") else model
        return _text_result(
            source_id=source_id,
            model=model,
            model_family=family,
            text=text,
            duration_sec=duration_sec,
            elapsed_sec=elapsed,
            usage=response.get("usage", {}),
        )

    def _role_aware_candidate(
        self, audio_path: Path, source_id: str, duration_sec: float, model: str
    ) -> dict:
        response, raw_text, elapsed = self._with_retry(
            lambda: self.audio_chat_transcriber(
                audio_path=audio_path,
                model=model,
                api_key=self.config.openrouter_api_key,
                timeout_sec=self.config.timeout_sec,
                max_tokens=self.config.max_audio_chat_tokens,
                role_aware=True,
            )
        )
        segments = parse_role_aware_response(raw_text, duration_sec=duration_sec)
        text = " ".join(segment["text"] for segment in segments)
        return {
            "schema_version": 1,
            "source_id": source_id,
            "provider": "openrouter_audio_context",
            "model": model,
            "model_family": f"{model}-role-aware",
            "role_aware": True,
            "transcript": {
                "language": "aze",
                "text": text,
                "audio_duration_sec": duration_sec,
                "elapsed_sec": round(elapsed, 3),
                "segments": segments,
            },
            "usage": response.get("usage", {}),
            "summary": {
                "status": "completed",
                "word_count": len(normalized_words(text)),
                "role_segment_count": len(segments),
                "overlap_segment_count": sum(
                    bool(segment.get("overlap")) for segment in segments
                ),
                "elapsed_sec": round(elapsed, 3),
                "cost": response.get("usage", {}).get("cost"),
                "accuracy_status": "awaiting_human_reference",
            },
        }

    def _chunked_text_candidate(
        self, audio_path: Path, source_id: str, duration_sec: float
    ) -> dict:
        decoded = decode_audio(audio_path)
        plans = plan_audio_chunks(
            decoded,
            target_sec=self.config.chunk_target_sec,
            overlap_sec=self.config.chunk_overlap_sec,
            boundary_search_sec=self.config.chunk_boundary_search_sec,
        )
        model = self.config.chunked_text_model
        rows: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="azcall-chunks-") as temporary:
            root = Path(temporary)
            paths = {
                plan.index: write_audio_chunk(
                    decoded, plan, root / f"chunk_{plan.index:04d}.wav"
                )
                for plan in plans
            }

            def transcribe_chunk(plan) -> dict:
                response, raw_text, elapsed = self._with_retry(
                    lambda: self.audio_chat_transcriber(
                        audio_path=paths[plan.index],
                        model=model,
                        api_key=self.config.openrouter_api_key,
                        timeout_sec=self.config.timeout_sec,
                        max_tokens=self.config.max_audio_chat_tokens,
                        role_aware=True,
                    )
                )
                segments = parse_role_aware_response(
                    raw_text, duration_sec=plan.duration_sec
                )
                text = " ".join(segment["text"] for segment in segments).strip()
                if not text:
                    raise ValueError("Chunk response has no transcript text")
                return {
                    "index": plan.index,
                    "start_sec": plan.start_sec,
                    "end_sec": plan.end_sec,
                    "text": text,
                    "elapsed_sec": elapsed,
                    "cost": response.get("usage", {}).get("cost"),
                }

            with ThreadPoolExecutor(
                max_workers=min(self.config.chunk_workers, len(plans))
            ) as pool:
                futures = {pool.submit(transcribe_chunk, plan): plan for plan in plans}
                for future in as_completed(futures):
                    rows.append(future.result())

        return build_chunked_text_result(
            source_id=source_id,
            model=model,
            duration_sec=duration_sec,
            chunks=rows,
        )

    def _stt_candidate(
        self, audio_path: Path, source_id: str, duration_sec: float, model: str
    ) -> dict:
        if model == "google/chirp-3" and duration_sec > 50.0:
            decoded = decode_audio(audio_path)
            plans = plan_audio_chunks(
                decoded,
                target_sec=45.0,
                overlap_sec=2.5,
                boundary_search_sec=1.5,
                min_tail_sec=4.0,
            )
            rows: list[dict] = []
            with tempfile.TemporaryDirectory(prefix="azcall-chirp-chunks-") as temporary:
                root = Path(temporary)
                paths = {
                    plan.index: write_audio_chunk(
                        decoded, plan, root / f"chunk_{plan.index:04d}.wav"
                    )
                    for plan in plans
                }

                def transcribe_chunk(plan) -> dict:
                    response, elapsed = self._with_retry(
                        lambda: self.stt_transcriber(
                            audio_path=paths[plan.index],
                            model=model,
                            api_key=self.config.openrouter_api_key,
                            language=self.config.language,
                            timeout_sec=self.config.timeout_sec,
                        )
                    )
                    text = str(response.get("text", "")).strip()
                    if not text:
                        raise ValueError("Chirp chunk response has no transcript text")
                    return {
                        "index": plan.index,
                        "start_sec": plan.start_sec,
                        "end_sec": plan.end_sec,
                        "text": text,
                        "elapsed_sec": elapsed,
                        "cost": response.get("usage", {}).get("cost"),
                    }

                with ThreadPoolExecutor(
                    max_workers=min(self.config.chunk_workers, len(plans))
                ) as pool:
                    futures = {
                        pool.submit(transcribe_chunk, plan): plan for plan in plans
                    }
                    for future in as_completed(futures):
                        rows.append(future.result())

            result = build_chunked_text_result(
                source_id=source_id,
                model=model,
                duration_sec=duration_sec,
                chunks=rows,
            )
            result["provider"] = "openrouter_chunked_stt"
            result["model_family"] = model
            result["chunking"]["reason"] = "provider_synchronous_duration_limit"
            return result

        response, elapsed = self._with_retry(
            lambda: self.stt_transcriber(
                audio_path=audio_path,
                model=model,
                api_key=self.config.openrouter_api_key,
                language=self.config.language,
                timeout_sec=self.config.timeout_sec,
            )
        )
        family = "openai-transcribe" if model.startswith("openai/") else model
        return _text_result(
            source_id=source_id,
            model=model,
            model_family=family,
            text=str(response.get("text", "")),
            duration_sec=duration_sec,
            elapsed_sec=elapsed,
            usage=response.get("usage", {}),
        )

    def _soniox_candidate(self, audio_path: Path, source_id: str) -> dict:
        response, elapsed = self._with_retry(
            lambda: self.soniox_transcriber(
                audio_path=audio_path,
                api_key=self.config.soniox_api_key,
                model=self.config.soniox_model,
                language_hints=self.config.soniox_language_hints,
                diarize=True,
                context=None,
                timeout_sec=self.config.timeout_sec,
            )
        )
        result = normalize_soniox_response(
            response=response,
            audio_path=audio_path,
            elapsed_sec=elapsed,
            model=self.config.soniox_model,
            context=None,
        )
        result["source_id"] = source_id
        return result

    def _role_candidate(self, audio_path: Path, source_id: str) -> dict:
        diarize = not self.config.elevenlabs_text_only
        response, elapsed = self._with_retry(
            lambda: self.elevenlabs_transcriber(
                audio_path=audio_path,
                api_key=self.config.elevenlabs_api_key,
                language_code=self.config.elevenlabs_language,
                model_id=self.config.elevenlabs_model,
                diarize=diarize,
                num_speakers=None,
                diarization_threshold=(
                    self.config.elevenlabs_diarization_threshold if diarize else None
                ),
                detect_speaker_roles=diarize,
                keyterms=list(self.config.keyterms),
                timeout_sec=self.config.timeout_sec,
            )
        )
        result = normalize_elevenlabs_response(
            response=response,
            audio_path=audio_path,
            elapsed_sec=elapsed,
            model_id=self.config.elevenlabs_model,
            roles_requested=diarize,
            keyterms=list(self.config.keyterms),
        )
        result["source_id"] = source_id
        return result

    def _run_role_audits(self, hybrid: dict) -> tuple[list[dict], list[dict]]:
        audits: list[dict] = []
        failures: list[dict] = []
        with ThreadPoolExecutor(max_workers=len(self.config.role_audit_models)) as pool:
            futures = {
                pool.submit(
                    self._with_retry,
                    lambda model=model: self.role_auditor(
                        result=hybrid,
                        api_key=self.config.openrouter_api_key,
                        model=model,
                        timeout_sec=self.config.timeout_sec,
                    ),
                ): model
                for model in self.config.role_audit_models
            }
            for future in as_completed(futures):
                model = futures[future]
                try:
                    audits.append(future.result())
                except Exception as error:
                    failures.append(
                        {"stage": "role_audit", "model": model, "error_type": type(error).__name__}
                    )
        audits.sort(key=lambda audit: self.config.role_audit_models.index(audit["model"]))
        return audits, failures

    def _run_context_role_audits(
        self, hybrid: dict, role_audits: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        audits: list[dict] = []
        failures: list[dict] = []
        with ThreadPoolExecutor(max_workers=len(self.config.context_role_models)) as pool:
            futures = {
                pool.submit(
                    self._with_retry,
                    lambda model=model: self.context_role_auditor(
                        result=hybrid,
                        audits=role_audits,
                        api_key=self.config.openrouter_api_key,
                        model=model,
                        minimum_confidence=self.config.min_role_confidence,
                        timeout_sec=self.config.timeout_sec,
                    ),
                ): model
                for model in self.config.context_role_models
            }
            for future in as_completed(futures):
                model = futures[future]
                try:
                    audits.append(future.result())
                except Exception as error:
                    failures.append(
                        {
                            "stage": "context_role_audit",
                            "model": model,
                            "error_type": type(error).__name__,
                        }
                    )
        audits.sort(
            key=lambda audit: self.config.context_role_models.index(audit["model"])
        )
        return audits, failures

    def repair_role_audits(self, result: dict) -> dict:
        if result.get("selected_pass") != "cloud_ensemble":
            raise ValueError("Only cloud ensemble results can repair role audits")
        existing_failures = result.get("ensemble", {}).get("provider_failures", [])
        if not existing_failures or any(
            failure.get("stage") != "role_audit" for failure in existing_failures
        ):
            raise ValueError("Result is not a role-audit-only failure")

        started = time.time()
        audits, audit_failures = self._run_role_audits(result)
        repaired = copy.deepcopy(result)
        ensemble = repaired.setdefault("ensemble", {})
        remaining_failures = [
            failure
            for failure in existing_failures
            if failure.get("stage") != "role_audit"
        ] + audit_failures
        context_audits: list[dict] = []
        if len(audits) == len(self.config.role_audit_models):
            context_audits, context_failures = self._run_context_role_audits(
                repaired, audits
            )
            remaining_failures.extend(context_failures)
            consensus = apply_consensus(
                result=repaired,
                audits=audits,
                minimum_confidence=self.config.min_role_confidence,
                context_audits=(
                    context_audits
                    if len(context_audits) == len(self.config.context_role_models)
                    else None
                ),
                context_minimum_confidence=self.config.min_context_role_confidence,
            )
            repaired["transcript"] = consensus["transcript"]
            ensemble["role_audit"] = consensus["role_audit"]
            segment_count = int(consensus["role_audit"].get("segment_count", 0))
            resolved = int(
                consensus["role_audit"].get("resolved_segment_count", 0)
            )
            repaired["role_confidence"] = round(
                resolved / max(segment_count, 1), 4
            )

        ensemble["configuration_digest"] = configuration_digest(self.config)
        ensemble["configuration"] = safe_configuration(self.config)
        ensemble["provider_failures"] = remaining_failures
        ensemble["provider_failure_count"] = len(remaining_failures)
        ensemble["status"] = (
            "review_required"
            if remaining_failures
            else "completed_requires_gold"
        )
        ensemble["elapsed_sec"] = round(
            float(ensemble.get("elapsed_sec") or 0.0) + time.time() - started,
            3,
        )
        incremental_cost = sum(
            float(audit.get("usage", {}).get("cost") or 0.0) for audit in audits
        )
        incremental_cost += sum(
            float(audit.get("usage", {}).get("cost") or 0.0)
            for audit in context_audits
        )
        ensemble["reported_cost"] = round(
            float(ensemble.get("reported_cost") or 0.0) + incremental_cost,
            8,
        )

        role_audit = ensemble.get("role_audit", {})
        repaired["quality"] = {
            "decision": "review_required",
            "score": None,
            "metrics": {
                "text_candidate_count": len(
                    ensemble.get("selection", {}).get("selected_models", [])
                ),
                "review_region_count": int(
                    ensemble.get("adjudication", {}).get(
                        "review_region_count", 0
                    )
                ),
                "role_unanimous_segment_ratio": repaired.get(
                    "role_confidence", 0.0
                ),
            },
            "findings": [
                {
                    "code": "ENSEMBLE_REQUIRES_HUMAN_GOLD",
                    "severity": "warning",
                    "message": (
                        "Accuracy is not certified until adjudicated human gold exists."
                    ),
                    "evidence": {},
                }
            ],
            "accuracy_status": "awaiting_adjudicated_human_gold",
        }
        if remaining_failures:
            repaired["quality"]["findings"].append(
                {
                    "code": "ENSEMBLE_PROVIDER_DEGRADED",
                    "severity": "warning",
                    "message": "One or more ensemble providers did not complete.",
                    "evidence": {"failure_count": len(remaining_failures)},
                }
            )
        return repaired

    def __call__(self, audio_path: Path, local_result: dict) -> dict:
        started = time.time()
        source_id = str(local_result.get("source_id") or "")
        if not source_id:
            raise ValueError("Local pipeline result has no source_id")
        failures: list[dict] = []
        sortformer_candidate: dict | None = None
        sortformer_failure: dict | None = None
        with tempfile.TemporaryDirectory(prefix="azcall-ensemble-") as temporary:
            normalized_path = write_normalized_wav(
                audio_path, Path(temporary) / "input.wav"
            )
            profile = AudioInspector().inspect(normalized_path)
            duration = float(profile.duration_sec)
            cloud_text_results: list[dict] = []
            role_aware_results: list[dict] = []
            chunked_text_result: dict | None = None
            role_result: dict | None = None
            gemini_transcribe_result: dict | None = None
            gemini_vocabulary_result: dict | None = None
            gemini_diarized_result: dict | None = None
            level_normalized_result: dict | None = None
            jobs: dict = {}
            worker_count = (
                len(self.config.audio_chat_models)
                + len(self.config.stt_models)
                + len(self.config.role_aware_audio_models)
                + 1
                + int(self.config.chunked_text_enabled)
                + int(self.config.soniox_enabled)
                + int(self.config.sortformer_enabled)
                + (4 * int(self.config.validated_selector_enabled))
            )
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                if self.config.validated_selector_enabled:
                    level_normalized_path = write_level_normalized_wav(
                        normalized_path,
                        Path(temporary) / "input-level-normalized.wav",
                    )
                    gemini_base_future = pool.submit(
                        self._gemini_transcribe_candidate,
                        normalized_path,
                        source_id,
                    )
                    jobs[gemini_base_future] = (
                        "validated_selector_transcribe",
                        self.config.validated_selector_transcribe_model,
                    )
                    jobs[
                        pool.submit(
                            self._gemini_transcribe_candidate_after,
                            gemini_base_future,
                            normalized_path,
                            source_id,
                            custom_vocabulary=(
                                VALIDATED_SELECTOR_DOMAIN_VOCABULARY
                            ),
                        )
                    ] = (
                        "validated_selector_vocabulary",
                        self.config.validated_selector_transcribe_model,
                    )
                    jobs[
                        pool.submit(
                            self._gemini_transcribe_candidate_after,
                            gemini_base_future,
                            normalized_path,
                            source_id,
                            diarize=True,
                            word_timestamps=True,
                        )
                    ] = (
                        "validated_selector_diarized",
                        self.config.validated_selector_transcribe_model,
                    )
                    jobs[
                        pool.submit(
                            self._audio_chat_candidate,
                            level_normalized_path,
                            source_id,
                            duration,
                            self.config.validated_selector_level_model,
                        )
                    ] = (
                        "validated_selector_level",
                        self.config.validated_selector_level_model,
                    )
                if self.config.sortformer_enabled:
                    jobs[
                        pool.submit(self.sortformer_diarizer, normalized_path)
                    ] = (
                        "sortformer_diarization",
                        "nvidia/diar_streaming_sortformer_4spk-v2.1",
                    )
                if self.config.chunked_text_enabled:
                    jobs[
                        pool.submit(
                            self._chunked_text_candidate,
                            normalized_path,
                            source_id,
                            duration,
                        )
                    ] = ("chunked_text", self.config.chunked_text_model)
                for model in self.config.audio_chat_models:
                    jobs[
                        pool.submit(
                            self._audio_chat_candidate,
                            normalized_path,
                            source_id,
                            duration,
                            model,
                        )
                    ] = ("audio_chat", model)
                for model in self.config.stt_models:
                    jobs[
                        pool.submit(
                            self._stt_candidate,
                            normalized_path,
                            source_id,
                            duration,
                            model,
                        )
                    ] = ("stt", model)
                for model in self.config.role_aware_audio_models:
                    jobs[
                        pool.submit(
                            self._role_aware_candidate,
                            normalized_path,
                            source_id,
                            duration,
                            model,
                        )
                    ] = ("role_aware_audio", model)
                if self.config.soniox_enabled:
                    jobs[
                        pool.submit(
                            self._soniox_candidate,
                            normalized_path,
                            source_id,
                        )
                    ] = ("soniox", self.config.soniox_model)
                jobs[pool.submit(self._role_candidate, normalized_path, source_id)] = (
                    "roles",
                    self.config.elevenlabs_model,
                )
                for future in as_completed(jobs):
                    stage, model = jobs[future]
                    try:
                        result = future.result()
                        if stage != "sortformer_diarization":
                            _validate_provider_transcript_density(
                                result, duration_sec=duration
                            )
                        if stage == "roles":
                            role_result = result
                        elif stage == "chunked_text":
                            chunked_text_result = result
                        elif stage == "role_aware_audio":
                            role_aware_results.append(result)
                        elif stage == "sortformer_diarization":
                            sortformer_candidate = result
                        elif stage == "validated_selector_transcribe":
                            gemini_transcribe_result = result
                        elif stage == "validated_selector_vocabulary":
                            gemini_vocabulary_result = result
                        elif stage == "validated_selector_diarized":
                            gemini_diarized_result = result
                        elif stage == "validated_selector_level":
                            level_normalized_result = result
                        else:
                            cloud_text_results.append(result)
                    except Exception as error:
                        failure = {
                            "stage": stage,
                            "model": model,
                            "error_type": type(error).__name__,
                            **_provider_failure_detail(error),
                        }
                        if stage == "sortformer_diarization":
                            sortformer_failure = failure
                        else:
                            failures.append(failure)

        cloud_text_results.sort(
            key=lambda result: (
                (*self.config.audio_chat_models, *self.config.stt_models).index(result["model"])
                if result["model"] in (*self.config.audio_chat_models, *self.config.stt_models)
                else len(self.config.audio_chat_models) + len(self.config.stt_models)
            )
        )
        role_aware_results.sort(
            key=lambda result: self.config.role_aware_audio_models.index(
                result["model"]
            )
        )
        local_candidate = _local_text_candidate(local_result)
        text_results = [*role_aware_results, *cloud_text_results]
        if self.config.elevenlabs_text_only and role_result is not None:
            text_results.append(role_result)
        if chunked_text_result is not None:
            text_results.insert(0, chunked_text_result)
        if local_candidate is not None and (
            self.config.include_local_text_candidate or len(text_results) < 2
        ):
            text_results.append(local_candidate)

        hybrid: dict | None = None
        selection: dict = {}
        adjudication: dict = {}
        guard_findings: list[dict] = []
        soniox_result = next(
            (
                result
                for result in cloud_text_results
                if result.get("provider") == "soniox"
                and result.get("model") == self.config.soniox_model
            ),
            None,
        )
        timing_result = (
            soniox_result if self.config.elevenlabs_text_only else role_result
        )
        if (
            not self.config.elevenlabs_text_only
            and timing_result is not None
            and len(text_results) >= 2
        ):
            try:
                adjudicated, hybrid = build_ensemble(
                    text_results=text_results,
                    role_result=timing_result,
                    min_confidence=self.config.min_text_confidence,
                )
                selection = hybrid.get("selection", {})
                adjudication = adjudicated.get("summary", {})
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "TEXT_ENSEMBLE_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "text_ensemble",
                        "model": "adaptive",
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )

        if timing_result is not None and self.config.rover_enabled:
            try:
                rover_candidate = _production_rover_candidate(
                    text_results=[
                        *role_aware_results,
                        *cloud_text_results,
                        *([role_result] if role_result is not None else []),
                    ],
                )
                if rover_candidate is not None:
                    fallback_selection = selection
                    hybrid = fuse_results(
                        text_result=rover_candidate,
                        role_result=timing_result,
                        allow_unmapped_timing=self.config.elevenlabs_text_only,
                    )
                    selection = {
                        "primary_model": rover_candidate["model"],
                        "selected_models": (
                            list(PRODUCTION_SELECTOR_MODELS)
                            if rover_candidate["configuration"]["selector_enabled"]
                            else list(PRODUCTION_ROVER_MODELS)
                        ),
                        "excluded_models": [],
                        "selection_status": (
                            "cross_validated_token_selector"
                            if rover_candidate["configuration"]["selector_enabled"]
                            else "cross_validated_word_level_rover"
                        ),
                        "strategy": PRODUCTION_ROVER_STRATEGY_VERSION,
                        "weights": list(PRODUCTION_ROVER_WEIGHTS),
                        "selector": {
                            "enabled": rover_candidate["configuration"][
                                "selector_enabled"
                            ],
                            "models": list(PRODUCTION_SELECTOR_MODELS),
                            "gap_insertions": False,
                            "protect_numeric": True,
                        },
                        "numeric_anchor_shadow": rover_candidate[
                            "numeric_anchor_shadow"
                        ],
                        "fallback_selection": fallback_selection,
                    }
                    adjudication = {
                        "strategy": PRODUCTION_ROVER_STRATEGY_VERSION,
                        "review_region_count": 0,
                        "requires_human_gold": True,
                    }
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "ROVER_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "word_level_rover",
                        "model": PRODUCTION_ROVER_STRATEGY_VERSION,
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )
        if (
            hybrid is None
            and self.config.guarded_pairwise_fallback_enabled
            and role_result is not None
            and soniox_result is not None
        ):
            try:
                pairwise_candidate, pairwise_gate = _guarded_pairwise_candidate(
                    scribe_result=role_result,
                    soniox_result=soniox_result,
                    local_result=local_result,
                    minimum_agreement=(
                        self.config.guarded_pairwise_min_agreement
                    ),
                )
                if pairwise_candidate is None:
                    guard_findings.append(
                        {
                            "code": "GUARDED_PAIRWISE_ROUTE_REJECTED",
                            "severity": "warning",
                            "message": (
                                "Scribe/Soniox fallback did not pass its "
                                "agreement and overlap gates."
                            ),
                            "evidence": pairwise_gate,
                        }
                    )
                else:
                    local_timing = copy.deepcopy(local_result)
                    local_timing.setdefault("capabilities", {})[
                        "word_timestamps_returned"
                    ] = True
                    hybrid = fuse_results(
                        text_result=pairwise_candidate,
                        role_result=local_timing,
                        allow_unmapped_timing=True,
                    )
                    hybrid["guarded_pairwise_gate"] = pairwise_gate
                    selection = {
                        "primary_model": pairwise_candidate["model"],
                        "selected_models": list(
                            pairwise_candidate["candidate_models"]
                        ),
                        "excluded_models": [],
                        "selection_status": "guarded_pairwise_cloud_fallback",
                        "strategy": GUARDED_PAIRWISE_STRATEGY_VERSION,
                        "gate": pairwise_gate,
                        "timing_source_model": "local_selected_transcript",
                    }
                    adjudication = {
                        "strategy": GUARDED_PAIRWISE_STRATEGY_VERSION,
                        "review_region_count": 0,
                        "requires_human_gold": True,
                        "auto_accept_status": (
                            "blocked_pending_representative_call_center_gold"
                        ),
                    }
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "GUARDED_PAIRWISE_ROUTE_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "guarded_pairwise_fallback",
                        "model": GUARDED_PAIRWISE_STRATEGY_VERSION,
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )
        if hybrid is None and timing_result is not None and local_candidate is not None:
            try:
                hybrid = fuse_results(
                    text_result=local_candidate,
                    role_result=timing_result,
                    allow_unmapped_timing=self.config.elevenlabs_text_only,
                )
                selection = {
                    "primary_model": local_candidate["model"],
                    "selected_models": [local_candidate["model"]],
                    "excluded_models": [],
                    "selection_status": "degraded_single_text_candidate",
                }
            except Exception as error:
                failures.append(
                    {"stage": "role_fusion", "model": timing_result.get("model"), "error_type": type(error).__name__}
                )

        if hybrid is None and timing_result is not None and role_aware_results:
            try:
                role_source = next(
                    (
                        result
                        for result in reversed(role_aware_results)
                        if result.get("model") == "google/gemini-3.7-flash"
                    ),
                    role_aware_results[-1],
                )
                hybrid = fuse_role_aware_results(
                    role_aware_result=role_source,
                    timing_result=timing_result,
                )
                selection = {
                    "primary_model": role_source.get("model"),
                    "selected_models": [role_source.get("model")],
                    "excluded_models": [
                        result.get("model") for result in cloud_text_results
                    ],
                    "selection_status": "full_context_role_aware_fallback",
                    "role_aware_stage": {
                        "status": "selected",
                        "role_source_model": role_source.get("model"),
                        "timing_source_model": timing_result.get("model"),
                        "candidate_count": 1,
                    },
                }
                adjudication = {
                    "strategy": "full_context_role_aware_with_provider_timing_v1",
                    "review_region_count": 0,
                    "requires_human_gold": True,
                }
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "FULL_CONTEXT_ROLE_ALIGNMENT_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "full_context_role_alignment",
                        "model": "role-aware-full-context",
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )

        if (
            chunked_text_result is not None
            and timing_result is not None
            and role_aware_results
        ):
            try:
                role_source = next(
                    (
                        result
                        for result in reversed(role_aware_results)
                        if result.get("model") == "google/gemini-3.7-flash"
                    ),
                    role_aware_results[-1],
                )
                role_timing_result = fuse_role_aware_results(
                    role_aware_result=role_source,
                    timing_result=timing_result,
                )
                hybrid = fuse_chunked_results(
                    chunked_text_result=chunked_text_result,
                    timing_result=role_timing_result,
                )
                selection = {
                    "primary_model": chunked_text_result.get("model"),
                    "selected_models": [chunked_text_result.get("model")],
                    "excluded_models": [
                        result.get("model") for result in cloud_text_results
                    ],
                    "selection_status": "chunked_text_full_context_roles",
                    "role_aware_stage": {
                        "status": "selected",
                        "role_source_model": role_source.get("model"),
                        "timing_source_model": timing_result.get("model"),
                        "candidate_count": 1,
                    },
                    "chunking": chunked_text_result.get("chunking", {}),
                }
                adjudication = {
                    "strategy": CHUNKED_TEXT_STRATEGY_VERSION,
                    "review_region_count": 0,
                    "requires_human_gold": True,
                }
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "CHUNKED_ROLE_ALIGNMENT_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "chunked_role_alignment",
                        "model": self.config.chunked_text_model,
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )

        if hybrid is not None and role_aware_results:
            try:
                role_source = next(
                    (
                        result
                        for result in role_aware_results
                        if result.get("model") == "google/gemini-3.7-flash"
                    ),
                    role_aware_results[0],
                )
                hybrid = map_provider_speaker_roles(
                    role_aware_result=role_source,
                    provider_result=hybrid,
                    use_word_level_roles=True,
                )
                selection["role_aware_stage"] = {
                    "status": "selected",
                    "role_source_model": role_source.get("model"),
                    "strategy": "word_level_role_transfer",
                    "candidate_count": len(role_aware_results),
                }
            except ValueError as error:
                guard_findings.append(
                    {
                        "code": "ROLE_AWARE_TRANSFER_HEALTH_GATE",
                        "severity": "warning",
                        "message": str(error)[:200],
                    }
                )
            except Exception as error:
                failures.append(
                    {
                        "stage": "role_aware_transfer",
                        "model": role_source.get("model"),
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:200],
                    }
                )

        role_audits: list[dict] = []
        context_role_audits: list[dict] = []
        acoustic_adjudication: dict = {"status": "disabled"}
        acoustic_selector_candidates: dict[str, dict] = {}
        validated_selector: dict = {"status": "disabled"}
        if hybrid is not None:
            role_audits, role_failures = self._run_role_audits(hybrid)
            failures.extend(role_failures)
            if len(role_audits) == len(self.config.role_audit_models):
                context_role_audits, context_role_failures = (
                    self._run_context_role_audits(hybrid, role_audits)
                )
                failures.extend(context_role_failures)
                hybrid = apply_consensus(
                    result=hybrid,
                    audits=role_audits,
                    minimum_confidence=self.config.min_role_confidence,
                    context_audits=(
                        context_role_audits
                        if len(context_role_audits)
                        == len(self.config.context_role_models)
                        else None
                    ),
                    context_minimum_confidence=self.config.min_context_role_confidence,
                )

        if (
            hybrid is not None
            and self.config.acoustic_adjudicator_enabled
            and soniox_result is not None
            and role_result is not None
        ):
            base_role_audit = copy.deepcopy(hybrid.get("role_audit", {}))
            try:
                (
                    hybrid,
                    acoustic_adjudication,
                    acoustic_selector_candidates,
                ) = self._run_acoustic_adjudicator(
                    audio_path=audio_path,
                    source_id=source_id,
                    production_result=hybrid,
                    soniox_result=soniox_result,
                    scribe_result=role_result,
                )
                hybrid["pre_acoustic_role_audit"] = base_role_audit
                selection["acoustic_adjudicator_stage"] = acoustic_adjudication
                adjudication = {
                    **adjudication,
                    "strategy": ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION,
                    "requires_human_gold": True,
                }
            except Exception as error:
                acoustic_adjudication = {
                    "status": "failed_baseline_retained",
                    "strategy": ACOUSTIC_ADJUDICATOR_STRATEGY_VERSION,
                    "model": self.config.acoustic_adjudicator_model,
                    "error_type": type(error).__name__,
                    **_provider_failure_detail(error),
                }
                failures.append(
                    {
                        "stage": "acoustic_adjudicator",
                        "model": self.config.acoustic_adjudicator_model,
                        "error_type": type(error).__name__,
                        **_provider_failure_detail(error),
                    }
                )
                selection["acoustic_adjudicator_stage"] = acoustic_adjudication

        if hybrid is not None and self.config.validated_selector_enabled:
            if (
                acoustic_selector_candidates
                and gemini_transcribe_result is not None
                and level_normalized_result is not None
            ):
                selector_anchor = copy.deepcopy(hybrid)
                try:
                    selector_candidates = {
                        **acoustic_selector_candidates,
                        "gemini35": gemini_transcribe_result,
                        "level": level_normalized_result,
                    }
                    hybrid, validated_selector = select_validated_candidate(
                        anchor_result=selector_anchor,
                        candidates=selector_candidates,
                    )
                    if (
                        gemini_vocabulary_result is not None
                        and gemini_diarized_result is not None
                    ):
                        try:
                            cascade_candidates = {
                                **selector_candidates,
                                "vocab": gemini_vocabulary_result,
                                "diarized": gemini_diarized_result,
                            }
                            hybrid, semantic_cascade = select_semantic_cascade(
                                anchor_result=selector_anchor,
                                validated_result=hybrid,
                                candidates=cascade_candidates,
                            )
                            adjudication = {
                                **adjudication,
                                "strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
                                "requires_human_gold": True,
                            }
                        except Exception as error:
                            semantic_cascade = {
                                "status": "failed_anchor_retained",
                                "strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
                                "error_type": type(error).__name__,
                                **_provider_failure_detail(error),
                            }
                            failures.append(
                                {
                                    "stage": "validated_candidate_cascade",
                                    "model": VALIDATED_CASCADE_STRATEGY_VERSION,
                                    "error_type": type(error).__name__,
                                    **_provider_failure_detail(error),
                                }
                            )
                    else:
                        semantic_cascade = {
                            "status": "unavailable_anchor_retained",
                            "strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
                            "missing_vocabulary_transcribe": (
                                gemini_vocabulary_result is None
                            ),
                            "missing_diarized_transcribe": (
                                gemini_diarized_result is None
                            ),
                        }
                    validated_selector = {
                        **validated_selector,
                        "semantic_cascade": semantic_cascade,
                    }
                    hybrid["validated_candidate_selector"] = validated_selector
                    selection["validated_candidate_selector_stage"] = (
                        validated_selector
                    )
                    selection["validated_candidate_cascade_stage"] = (
                        semantic_cascade
                    )
                    adjudication = {
                        **adjudication,
                        "strategy": adjudication.get("strategy")
                        if semantic_cascade["status"]
                        in {"selected", "anchor_retained", "unsafe_edit_fallback"}
                        else VALIDATED_SELECTOR_STRATEGY_VERSION,
                        "requires_human_gold": True,
                    }
                except Exception as error:
                    hybrid = selector_anchor
                    validated_selector = {
                        "status": "failed_anchor_retained",
                        "strategy": VALIDATED_SELECTOR_STRATEGY_VERSION,
                        "error_type": type(error).__name__,
                        **_provider_failure_detail(error),
                    }
                    failures.append(
                        {
                            "stage": "validated_candidate_selector",
                            "model": VALIDATED_SELECTOR_STRATEGY_VERSION,
                            "error_type": type(error).__name__,
                            **_provider_failure_detail(error),
                        }
                    )
                    selection["validated_candidate_selector_stage"] = (
                        validated_selector
                    )
                    selection["validated_candidate_cascade_stage"] = {
                        "status": "blocked_by_selector_failure",
                        "strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
                    }
            else:
                validated_selector = {
                    "status": "unavailable_anchor_retained",
                    "strategy": VALIDATED_SELECTOR_STRATEGY_VERSION,
                    "missing_acoustic_candidates": not bool(
                        acoustic_selector_candidates
                    ),
                    "missing_gemini_transcribe": gemini_transcribe_result is None,
                    "missing_level_normalized": level_normalized_result is None,
                }
                selection["validated_candidate_selector_stage"] = validated_selector
                selection["validated_candidate_cascade_stage"] = {
                    "status": "blocked_by_selector_unavailable",
                    "strategy": VALIDATED_CASCADE_STRATEGY_VERSION,
                }

        if hybrid is None:
            return self._degraded_result(
                local_result=local_result,
                failures=failures,
                elapsed_sec=time.time() - started,
            )
        measured_route = _measured_route_readiness(
            text_results=[
                *role_aware_results,
                *cloud_text_results,
                *([role_result] if role_result is not None else []),
            ],
            timing_result=timing_result,
            selection=selection,
            failures=failures,
            acoustic_adjudicator_required=(
                self.config.acoustic_adjudicator_enabled
            ),
            acoustic_adjudication=acoustic_adjudication,
            validated_selector_required=self.config.validated_selector_enabled,
            validated_selector=validated_selector,
        )
        return self._final_result(
            local_result=local_result,
            hybrid=hybrid,
            selection=selection,
            adjudication=adjudication,
            cloud_text_results=cloud_text_results,
            chunked_text_result=chunked_text_result,
            role_aware_results=role_aware_results,
            role_result=timing_result,
            role_audits=role_audits,
            context_role_audits=context_role_audits,
            guard_findings=guard_findings,
            failures=failures,
            measured_route=measured_route,
            elapsed_sec=time.time() - started,
            duration_sec=duration,
            sortformer_candidate=sortformer_candidate,
            sortformer_failure=sortformer_failure,
            acoustic_adjudication=acoustic_adjudication,
            validated_selector=validated_selector,
            level_normalized_result=level_normalized_result,
        )

    def _final_result(
        self,
        *,
        local_result: dict,
        hybrid: dict,
        selection: dict,
        adjudication: dict,
        cloud_text_results: list[dict],
        chunked_text_result: dict | None,
        role_aware_results: list[dict],
        role_result: dict,
        role_audits: list[dict],
        context_role_audits: list[dict],
        guard_findings: list[dict],
        failures: list[dict],
        measured_route: dict,
        elapsed_sec: float,
        duration_sec: float | None = None,
        sortformer_candidate: dict | None = None,
        sortformer_failure: dict | None = None,
        acoustic_adjudication: dict | None = None,
        validated_selector: dict | None = None,
        level_normalized_result: dict | None = None,
    ) -> dict:
        hybrid = merge_local_diarization(hybrid, local_result)
        hybrid = merge_verified_local_roles(hybrid, local_result)
        if self.config.exclude_system_prompts:
            hybrid = exclude_system_segments(hybrid)
        diarization_enhancement: dict = {"status": "disabled"}
        if self.config.sortformer_enabled:
            if sortformer_candidate is not None:
                hybrid, sortformer_selection = apply_guarded_sortformer_candidate(
                    hybrid,
                    sortformer_candidate,
                    duration_sec=float(
                        duration_sec
                        if duration_sec is not None
                        else local_result.get("audio", {}).get("duration_sec", 0.0)
                    ),
                    min_speech_coverage=(
                        self.config.sortformer_min_speech_coverage
                    ),
                    min_second_speaker_share=(
                        self.config.sortformer_min_second_speaker_share
                    ),
                )
                diarization_enhancement = {
                    "status": "completed",
                    **sortformer_selection,
                    "inference_sec": sortformer_candidate.get("inference_sec"),
                }
            else:
                diarization_enhancement = {
                    "status": "unavailable_baseline_retained",
                    "selected": "baseline",
                    "failure": sortformer_failure,
                }
        if not hybrid.get("role_identity", {}).get("verified"):
            # The final diarizer can replace provider speaker IDs. Re-run the
            # strict global consistency guard against those final IDs so a
            # complete four-source role agreement is not lost at deployment.
            hybrid = apply_global_speaker_role_consistency(hybrid)
            hybrid = apply_guarded_speaker_role_propagation(hybrid)
        if not hybrid.get("text_review_regions"):
            hybrid["text_review_regions"] = _uncalibrated_text_review_regions(
                hybrid
            )
            adjudication = {
                **adjudication,
                "review_region_count": len(hybrid["text_review_regions"]),
                "review_region_duration_sec": round(
                    sum(
                        region["end"] - region["start"]
                        for region in hybrid["text_review_regions"]
                    ),
                    3,
                ),
                "auto_accept_status": "blocked_pending_representative_gold",
            }
        final = copy.deepcopy(local_result)
        acoustic_selected = (
            (acoustic_adjudication or {}).get("status") == "selected"
        )
        acoustic_completed = (acoustic_adjudication or {}).get("status") in {
            "selected",
            "completed_baseline_retained",
        }
        validated_selector_completed = (validated_selector or {}).get("status") in {
            "selected",
            "anchor_retained",
            "unsafe_edit_fallback",
        }
        validated_cascade_completed = (
            (validated_selector or {}).get("semantic_cascade", {}).get("status")
            in {"selected", "anchor_retained", "unsafe_edit_fallback"}
        )
        cloud_pipeline_suffix = (
            "cloud-acoustic-validated-cascade-v6"
            if validated_cascade_completed
            else "cloud-acoustic-validated-selector-v5"
            if validated_selector_completed
            else "cloud-acoustic-guarded-ensemble-v3"
            if acoustic_completed
            else "cloud-ensemble-v1"
        )
        final["pipeline_version"] = (
            f"{local_result.get('pipeline_version', 'unknown')}+"
            f"{cloud_pipeline_suffix}"
        )
        final["selected_pass"] = "cloud_ensemble"
        final["transcript"] = hybrid["transcript"]
        final["diarization"] = hybrid.get(
            "diarization", final.get("diarization", {})
        )
        final["role_mapping"] = hybrid.get("role_mapping", {})
        final["role_identity"] = copy.deepcopy(hybrid.get("role_identity", {}))
        role_audit = hybrid.get("role_audit", {})
        segment_count = int(role_audit.get("segment_count", 0))
        resolved = int(
            role_audit.get(
                "resolved_segment_count",
                role_audit.get("unanimous_segment_count", 0),
            )
        )
        verified_role_transfer = hybrid.get("verified_local_role_transfer", {})
        acoustic_role_count = sum(
            str(segment.get("role", "unknown")) in {"operator", "customer"}
            for segment in hybrid.get("transcript", {}).get("segments", [])
        )
        acoustic_segment_count = len(
            hybrid.get("transcript", {}).get("segments", [])
        )
        final["role_confidence"] = (
            float(verified_role_transfer.get("word_coverage", 0.0))
            if hybrid.get("role_identity", {}).get("verified")
            else round(acoustic_role_count / max(acoustic_segment_count, 1), 4)
            if acoustic_selected
            else round(resolved / max(segment_count, 1), 4)
        )
        costs = [
            float(result.get("usage", {}).get("cost") or 0.0)
            for result in cloud_text_results
        ]
        if chunked_text_result is not None:
            costs.append(
                float(chunked_text_result.get("usage", {}).get("cost") or 0.0)
            )
        costs.extend(
            float(result.get("usage", {}).get("cost") or 0.0)
            for result in role_aware_results
        )
        costs.append(float(role_result.get("summary", {}).get("cost") or 0.0))
        costs.extend(
            float(audit.get("usage", {}).get("cost") or 0.0)
            for audit in role_audits
        )
        costs.extend(
            float(audit.get("usage", {}).get("cost") or 0.0)
            for audit in context_role_audits
        )
        unpriced_provider_stages: list[str] = []
        if acoustic_completed:
            unpriced_provider_stages.append("gemini_acoustic_adjudication")
        if self.config.validated_selector_enabled:
            unpriced_provider_stages.append("gemini_3_5_transcribe")
        if level_normalized_result is not None:
            costs.append(
                float(level_normalized_result.get("usage", {}).get("cost") or 0.0)
            )
        measured_route_degraded = (
            self.config.require_measured_route
            and measured_route.get("status") not in MEASURED_ROUTE_READY_STATUSES
        )
        final["ensemble"] = {
            "schema_version": 1,
            "configuration_digest": configuration_digest(self.config),
            "configuration": safe_configuration(self.config),
            "status": (
                "degraded_review_required"
                if measured_route_degraded
                else "review_required"
                if failures
                else "completed_requires_gold"
            ),
            "selection": selection,
            "text_strategy_comparison": hybrid.get("strategy_comparison", {}),
            "adjudication": adjudication,
            "alignment": hybrid.get("alignment", {}),
            "text_review_regions": hybrid.get("text_review_regions", []),
            "role_audit": role_audit,
            "pre_acoustic_role_audit": hybrid.get(
                "pre_acoustic_role_audit", {}
            ),
            "acoustic_adjudication": acoustic_adjudication
            or {"status": "disabled"},
            "validated_candidate_selector": validated_selector
            or {"status": "disabled"},
            "verified_local_role_transfer": verified_role_transfer,
            "role_aware": {
                "models": [result.get("model") for result in role_aware_results],
                "completed_model_count": len(role_aware_results),
                "selected_role_source": selection.get("role_aware_stage", {}).get(
                    "role_source_model"
                ),
            },
            "measured_route": measured_route,
            "chunked_text": (
                {
                    "status": "completed",
                    "model": chunked_text_result.get("model"),
                    "strategy": chunked_text_result.get("chunking", {}).get(
                        "strategy"
                    ),
                    "chunk_count": chunked_text_result.get("chunking", {}).get(
                        "chunk_count", 0
                    ),
                }
                if chunked_text_result is not None
                else {"status": "unavailable"}
            ),
            "guard_findings": guard_findings,
            "provider_failure_count": len(failures),
            "provider_failures": failures,
            "elapsed_sec": round(elapsed_sec, 3),
            "reported_cost": round(sum(costs), 8),
            "reported_cost_complete": not unpriced_provider_stages,
            "unpriced_provider_stages": unpriced_provider_stages,
            "accuracy_status": "awaiting_adjudicated_human_gold",
            "diarization_enhancement": diarization_enhancement,
        }
        findings = [
            {
                "code": "ENSEMBLE_REQUIRES_HUMAN_GOLD",
                "severity": "warning",
                "message": "Accuracy is not certified until adjudicated human gold exists.",
                "evidence": {},
            }
        ]
        if failures:
            findings.append(
                {
                    "code": "ENSEMBLE_PROVIDER_DEGRADED",
                    "severity": "warning",
                    "message": "One or more ensemble providers did not complete.",
                    "evidence": {"failure_count": len(failures)},
                }
            )
        if guard_findings:
            findings.append(
                {
                    "code": "ENSEMBLE_TEXT_HEALTH_GATE",
                    "severity": "warning",
                    "message": (
                        "Cloud transcript candidates diverged; the local transcript "
                        "was retained for explicit review."
                    ),
                    "evidence": {"finding_count": len(guard_findings)},
                }
            )
        if measured_route_degraded:
            findings.append(
                {
                    "code": "MEASURED_PRODUCTION_ROUTE_INCOMPLETE",
                    "severity": "critical",
                    "message": (
                        "The Gold-measured four-provider transcript route did not "
                        "complete; this result must not be treated as production-ready."
                    ),
                    "evidence": {
                        "missing_text_models": measured_route.get(
                            "missing_text_models", []
                        ),
                        "completed_timing_model": measured_route.get(
                            "completed_timing_model"
                        ),
                        "rover_applied": measured_route.get("rover_applied", False),
                        "validated_selector_status": measured_route.get(
                            "validated_selector_status", "disabled"
                        ),
                    },
                }
            )
        if sortformer_failure is not None:
            findings.append(
                {
                    "code": "SORTFORMER_UNAVAILABLE_BASELINE_RETAINED",
                    "severity": "warning",
                    "message": (
                        "The optional overlap-aware diarizer was unavailable; "
                        "the established baseline diarization was retained."
                    ),
                    "evidence": {
                        "error_type": sortformer_failure.get("error_type"),
                        "error_code": sortformer_failure.get("error_code"),
                    },
                }
            )
        local_quality = copy.deepcopy(local_result.get("quality") or {})
        local_score = local_quality.get("score")
        local_metrics = local_quality.get("metrics")
        runtime_score, runtime_metrics = _runtime_ensemble_evidence(
            local_score=local_score,
            local_metrics=local_metrics,
            measured_route=measured_route,
            role_assignment_confidence=final["role_confidence"],
        )
        final["quality"] = {
            "decision": "review_required",
            # This is a call-specific analysis-confidence score from local
            # acoustic, transcript and speaker evidence. It is deliberately
            # not presented as human-Gold word accuracy.
            "score": runtime_score,
            "score_basis": "runtime_ensemble_evidence",
            "metrics": {
                **runtime_metrics,
                "text_candidate_count": len(selection.get("selected_models", [])),
                "review_region_count": int(adjudication.get("review_region_count", 0)),
                "role_unanimous_segment_ratio": final["role_confidence"],
            },
            "findings": findings,
            "accuracy_status": "awaiting_adjudicated_human_gold",
        }
        return final

    def _degraded_result(
        self, *, local_result: dict, failures: list[dict], elapsed_sec: float
    ) -> dict:
        final = copy.deepcopy(local_result)
        local_selected_pass = final.get("selected_pass")
        final["selected_pass"] = "local_degraded_fallback"
        final["ensemble"] = {
            "schema_version": 1,
            "configuration_digest": configuration_digest(self.config),
            "configuration": safe_configuration(self.config),
            "status": "degraded_review_required",
            "provider_failure_count": len(failures),
            "provider_failures": failures,
            "elapsed_sec": round(elapsed_sec, 3),
            "reported_cost": None,
            "accuracy_status": "awaiting_adjudicated_human_gold",
            "local_selected_pass": local_selected_pass,
        }
        if self.config.require_measured_route:
            final["ensemble"]["measured_route"] = _measured_route_readiness(
                text_results=[],
                timing_result=None,
                selection={},
                acoustic_adjudicator_required=(
                    self.config.acoustic_adjudicator_enabled
                ),
                validated_selector_required=self.config.validated_selector_enabled,
            )
        local_quality = copy.deepcopy(local_result.get("quality") or {})
        local_findings = local_quality.get("findings")
        local_metrics = local_quality.get("metrics")
        local_score = local_quality.get("score")
        final["quality"] = {
            "decision": "review_required",
            "score": local_score if isinstance(local_score, (int, float)) else None,
            "score_basis": "local_acoustic_and_attribution_evidence",
            "metrics": local_metrics if isinstance(local_metrics, dict) else {},
            "findings": [
                {
                    "code": "CLOUD_ENSEMBLE_UNAVAILABLE",
                    "severity": "critical",
                    "message": "Cloud ensemble could not produce a role-safe combined result.",
                    "evidence": {"failure_count": len(failures)},
                },
                *(local_findings if isinstance(local_findings, list) else []),
            ],
            "accuracy_status": "awaiting_adjudicated_human_gold",
        }
        return final
