from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .audio import AudioInspector, load_pcm16_mono, resample_linear
from .diarization import merge_intervals
from .models import DiarizationResult


@dataclass(frozen=True, slots=True)
class VoiceRoleThresholds:
    min_similarity: float = 0.65
    min_margin: float = 0.12
    min_query_sec: float = 6.0
    min_enrollment_sec: float = 6.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError("Voice similarity threshold must be between 0 and 1")
        if not 0.0 <= self.min_margin <= 2.0:
            raise ValueError("Voice margin threshold must be between 0 and 2")
        if self.min_query_sec <= 0 or self.min_enrollment_sec <= 0:
            raise ValueError("Voice audio duration thresholds must be positive")


@dataclass(frozen=True, slots=True)
class VoiceRoleMatch:
    decision: str
    selected_speaker: int | None
    reasons: tuple[str, ...]
    similarities: dict[int, float]
    margin: float
    thresholds: VoiceRoleThresholds

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "selected_speaker": self.selected_speaker,
            "reasons": list(self.reasons),
            "similarities": {
                str(speaker): score for speaker, score in self.similarities.items()
            },
            "margin": self.margin,
            "thresholds": asdict(self.thresholds),
            "contains_embedding": False,
        }


def interval_duration(intervals: list[tuple[float, float]]) -> float:
    return sum(max(0.0, end - start) for start, end in intervals)


def _subtract_blockers(
    start: float,
    end: float,
    blockers: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    remaining = [(start, end)]
    for blocked_start, blocked_end in blockers:
        updated: list[tuple[float, float]] = []
        for left, right in remaining:
            if blocked_end <= left or blocked_start >= right:
                updated.append((left, right))
                continue
            if blocked_start > left:
                updated.append((left, min(right, blocked_start)))
            if blocked_end < right:
                updated.append((max(left, blocked_end), right))
        remaining = updated
    return remaining


def clean_speaker_intervals(
    diarization: DiarizationResult,
    speaker: int,
    *,
    min_interval_sec: float = 0.6,
    overlap_padding_sec: float = 0.1,
    max_duration_sec: float = 30.0,
) -> list[tuple[float, float]]:
    """Return bounded, non-overlap speech suitable for biometric comparison."""
    if min_interval_sec <= 0 or max_duration_sec <= 0:
        raise ValueError("Voice interval durations must be positive")
    if overlap_padding_sec < 0:
        raise ValueError("Overlap padding must be non-negative")
    target = merge_intervals(
        [
            (turn.start, turn.end)
            for turn in diarization.turns
            if turn.speaker == speaker
        ]
    )
    blockers = merge_intervals(
        [
            (
                max(0.0, start - overlap_padding_sec),
                end + overlap_padding_sec,
            )
            for start, end in diarization.overlap_intervals
        ]
    )
    clean: list[tuple[float, float]] = []
    remaining_budget = max_duration_sec
    for start, end in target:
        for left, right in _subtract_blockers(start, end, blockers):
            duration = right - left
            if duration < min_interval_sec or remaining_budget <= 0:
                continue
            accepted_end = min(right, left + remaining_budget)
            if accepted_end - left >= min_interval_sec:
                clean.append((left, accepted_end))
                remaining_budget -= accepted_end - left
    return clean


def split_intervals(
    intervals: list[tuple[float, float]],
    *,
    min_side_sec: float = 1.5,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Split ordered speech into disjoint enrollment and query halves."""
    if min_side_sec <= 0:
        raise ValueError("Minimum split duration must be positive")
    ordered = merge_intervals(intervals)
    total = interval_duration(ordered)
    epsilon = 1e-6
    if total + epsilon < min_side_sec * 2:
        return [], []
    cut = total / 2
    enrollment: list[tuple[float, float]] = []
    query: list[tuple[float, float]] = []
    consumed = 0.0
    for start, end in ordered:
        duration = end - start
        if consumed >= cut:
            query.append((start, end))
        elif consumed + duration <= cut:
            enrollment.append((start, end))
        else:
            boundary = start + (cut - consumed)
            enrollment.append((start, boundary))
            query.append((boundary, end))
        consumed += duration
    if (
        interval_duration(enrollment) + epsilon < min_side_sec
        or interval_duration(query) + epsilon < min_side_sec
    ):
        return [], []
    return enrollment, query


def _unit_vector(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("Speaker embedding must contain finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Speaker embedding norm is zero")
    return vector / norm


def match_expected_operator(
    enrollment: np.ndarray,
    candidates: dict[int, np.ndarray],
    candidate_durations_sec: dict[int, float],
    thresholds: VoiceRoleThresholds | None = None,
) -> VoiceRoleMatch:
    """Match one consented operator enrollment to diarized call speakers."""
    thresholds = thresholds or VoiceRoleThresholds()
    if len(candidates) < 2:
        return VoiceRoleMatch(
            decision="review_required",
            selected_speaker=None,
            reasons=("INSUFFICIENT_CANDIDATE_SPEAKERS",),
            similarities={},
            margin=0.0,
            thresholds=thresholds,
        )
    reference = _unit_vector(enrollment)
    similarities: dict[int, float] = {}
    for speaker, candidate in candidates.items():
        normalized = _unit_vector(candidate)
        if normalized.size != reference.size:
            raise ValueError("Speaker embedding dimensions do not match")
        similarities[speaker] = round(float(np.dot(reference, normalized)), 4)
    ranked = sorted(similarities.items(), key=lambda item: item[1], reverse=True)
    selected_speaker, top_score = ranked[0]
    margin = round(top_score - ranked[1][1], 4)
    reasons: list[str] = []
    if candidate_durations_sec.get(selected_speaker, 0.0) < thresholds.min_query_sec:
        reasons.append("INSUFFICIENT_QUERY_AUDIO")
    if top_score < thresholds.min_similarity:
        reasons.append("LOW_VOICE_SIMILARITY")
    if margin < thresholds.min_margin:
        reasons.append("LOW_VOICE_MARGIN")
    return VoiceRoleMatch(
        decision="accepted" if not reasons else "review_required",
        selected_speaker=selected_speaker,
        reasons=tuple(reasons),
        similarities=similarities,
        margin=margin,
        thresholds=thresholds,
    )


class LocalSpeakerEmbedder:
    """Local-only wrapper; raw biometric vectors are never serialized here."""

    def __init__(
        self,
        model: str | Path,
        *,
        num_threads: int = 2,
        sample_rate: int = 16000,
    ) -> None:
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model),
            num_threads=num_threads,
            provider="cpu",
        )
        if not config.validate():
            raise ValueError("Invalid speaker embedding model configuration")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.sample_rate = sample_rate

    def embed_pcm16(
        self,
        pcm16: np.ndarray,
        source_sample_rate: int,
        intervals: list[tuple[float, float]],
    ) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for start, end in intervals:
            left = max(0, int(round(start * source_sample_rate)))
            right = min(pcm16.size, int(round(end * source_sample_rate)))
            if right > left:
                chunks.append(pcm16[left:right].astype(np.float32) / 32768.0)
        if not chunks:
            raise ValueError("No audio is available for speaker embedding")
        signal = np.concatenate(chunks)
        signal = resample_linear(signal, source_sample_rate, self.sample_rate)
        if signal.size < int(self.sample_rate * 0.6):
            raise ValueError("Speaker embedding audio is shorter than 0.6 seconds")
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=self.sample_rate, waveform=signal)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Speaker embedding extractor rejected the audio")
        return _unit_vector(np.asarray(self._extractor.compute(stream)))

    def embed_intervals(
        self,
        audio_path: str | Path,
        intervals: list[tuple[float, float]],
    ) -> np.ndarray:
        pcm16, sample_rate = load_pcm16_mono(audio_path)
        return self.embed_pcm16(pcm16, sample_rate, intervals)

    def embed_audio(
        self,
        audio_path: str | Path,
        *,
        max_duration_sec: float = 30.0,
        min_duration_sec: float = 0.6,
    ) -> np.ndarray:
        pcm16, sample_rate = load_pcm16_mono(audio_path)
        duration = min(pcm16.size / sample_rate, max_duration_sec)
        if duration < min_duration_sec:
            raise ValueError(
                f"Speaker enrollment requires at least {min_duration_sec:.1f} seconds"
            )
        return self.embed_pcm16(pcm16, sample_rate, [(0.0, duration)])


def match_enrollment_to_call(
    embedder: LocalSpeakerEmbedder,
    enrollment_path: str | Path,
    call_path: str | Path,
    diarization: DiarizationResult,
    thresholds: VoiceRoleThresholds | None = None,
) -> VoiceRoleMatch:
    """Compare a consented single-operator clip with non-overlap call speakers."""
    thresholds = thresholds or VoiceRoleThresholds()
    validate_enrollment_audio(enrollment_path, thresholds)
    enrollment = embedder.embed_audio(
        enrollment_path,
        min_duration_sec=thresholds.min_enrollment_sec,
    )
    return match_voiceprint_to_call(
        embedder,
        enrollment,
        call_path,
        diarization,
        thresholds,
    )


def validate_enrollment_audio(
    enrollment_path: str | Path,
    thresholds: VoiceRoleThresholds | None = None,
):
    """Validate consented enrollment audio before creating a biometric vector."""
    thresholds = thresholds or VoiceRoleThresholds()
    enrollment_profile = AudioInspector().inspect(enrollment_path)
    if enrollment_profile.channels != 1:
        raise ValueError("Operator enrollment must be a mono single-speaker clip")
    if enrollment_profile.vad_speech_sec + 1e-6 < thresholds.min_enrollment_sec:
        raise ValueError("Operator enrollment has insufficient detected speech")
    if enrollment_profile.clipped_sample_pct > 1.0:
        raise ValueError("Operator enrollment is excessively clipped")
    return enrollment_profile


def match_voiceprint_to_call(
    embedder: LocalSpeakerEmbedder,
    enrollment: np.ndarray,
    call_path: str | Path,
    diarization: DiarizationResult,
    thresholds: VoiceRoleThresholds | None = None,
) -> VoiceRoleMatch:
    """Match an already validated in-memory voiceprint to call speakers."""
    thresholds = thresholds or VoiceRoleThresholds()
    pcm16, sample_rate = load_pcm16_mono(call_path)
    candidates: dict[int, np.ndarray] = {}
    durations: dict[int, float] = {}
    for speaker in sorted(diarization.speaker_durations_sec):
        intervals = clean_speaker_intervals(diarization, speaker)
        duration = interval_duration(intervals)
        if duration < thresholds.min_query_sec:
            continue
        candidates[speaker] = embedder.embed_pcm16(pcm16, sample_rate, intervals)
        durations[speaker] = duration
    return match_expected_operator(enrollment, candidates, durations, thresholds)


def voice_match_confidence(match: VoiceRoleMatch) -> float:
    """Conservative confidence used only after all voice gates pass."""
    if match.decision != "accepted" or match.selected_speaker is None:
        return 0.0
    top = match.similarities[match.selected_speaker]
    similarity_span = max(1e-6, 1.0 - match.thresholds.min_similarity)
    similarity_strength = min(
        1.0, max(0.0, (top - match.thresholds.min_similarity) / similarity_span)
    )
    margin_span = max(1e-6, 1.0 - match.thresholds.min_margin)
    margin_strength = min(
        1.0, max(0.0, (match.margin - match.thresholds.min_margin) / margin_span)
    )
    return round(0.75 + 0.15 * similarity_strength + 0.10 * margin_strength, 3)
