from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {_json_safe(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    return value


@dataclass(slots=True)
class Word:
    start: float
    end: float
    text: str
    probability: float
    speaker: int | None = None
    role: str | None = None
    overlap: bool = False
    speaker_confidence: float | None = None
    speaker_candidates: list[int] = field(default_factory=list)
    attribution: str = "unassigned"


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    words: list[Word] = field(default_factory=list)


@dataclass(slots=True)
class TranscriptPass:
    name: str
    model: str
    language: str
    language_probability: float
    audio_duration_sec: float
    speech_duration_sec: float
    elapsed_sec: float
    segments: list[TranscriptSegment]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(segment.text.strip() for segment in self.segments if segment.text.strip())

    @property
    def words(self) -> list[Word]:
        return [word for segment in self.segments for word in segment.words]


@dataclass(slots=True)
class AudioProfile:
    path: str
    channels: int
    sample_rate_hz: int
    sample_width_bits: int
    duration_sec: float
    peak_dbfs: float
    rms_dbfs: float
    clipped_sample_pct: float
    vad_speech_sec: float
    vad_speech_pct: float
    median_speech_dbfs: float
    median_nonspeech_dbfs: float
    level_separation_db: float
    codec: str = "unknown"
    container: str = "unknown"


@dataclass(slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: int


@dataclass(slots=True)
class DiarizationResult:
    sample_rate_hz: int
    turns: list[SpeakerTurn]
    speaker_durations_sec: dict[int, float]
    overlap_intervals: list[tuple[float, float]]
    overlap_duration_sec: float
    strategy: str = "model"


@dataclass(slots=True)
class QualityFinding:
    code: str
    severity: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QualityReport:
    decision: str
    score: float
    metrics: dict[str, Any]
    findings: list[QualityFinding]

    @property
    def critical_count(self) -> int:
        return sum(finding.severity == "critical" for finding in self.findings)

    @property
    def warning_count(self) -> int:
        return sum(finding.severity == "warning" for finding in self.findings)


@dataclass(slots=True)
class PipelineResult:
    pipeline_version: str
    source_id: str
    operator_name: str | None
    audio: AudioProfile
    diarization: DiarizationResult
    selected_pass: str
    transcript: TranscriptPass
    quality: QualityReport
    role_mapping: dict[int, str]
    role_confidence: float
    attempts: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))
