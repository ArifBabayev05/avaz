from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .models import (
    AudioProfile,
    DiarizationResult,
    QualityFinding,
    QualityReport,
    TranscriptPass,
)
from .uncertainty import confidence_regions


AZ_WORD_PATTERN = re.compile(r"[\wƏÖÜĞÇŞİIəöüğçşı]+", flags=re.UNICODE)
_AZ_LOWER_TRANSLATION = str.maketrans({"İ": "i", "I": "ı"})


def normalize_word(text: str) -> str:
    return text.translate(_AZ_LOWER_TRANSLATION).lower()


@dataclass(slots=True)
class QualityThresholds:
    repetition_ngram_size: int = 4
    repetition_max_count: int = 5
    repetition_duplicate_ratio: float = 0.08
    lexical_entropy_critical: float = 0.55
    low_word_probability: float = 0.55
    low_confidence_warning_ratio: float = 0.08
    low_confidence_critical_ratio: float = 0.18
    mean_probability_warning: float = 0.76
    words_per_speech_second_min: float = 0.25
    words_per_speech_second_max: float = 3.1
    segment_repetition_max_count: int = 4
    overlap_warning_ratio: float = 0.08
    overlap_critical_ratio: float = 0.18


def normalized_words(text: str) -> list[str]:
    return [normalize_word(match.group(0)) for match in AZ_WORD_PATTERN.finditer(text)]


def lexical_entropy_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    counts = Counter(words)
    entropy = -sum(
        (count / len(words)) * math.log2(count / len(words)) for count in counts.values()
    )
    return entropy / max(math.log2(max(2, len(words))), 1e-9)


def repetition_metrics(words: list[str], n: int = 4) -> dict[str, object]:
    if len(words) < n:
        return {"max_count": 0, "duplicate_ratio": 0.0, "top": []}
    ngrams = [tuple(words[index : index + n]) for index in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    duplicate_count = sum(count - 1 for count in counts.values() if count > 1)
    return {
        "max_count": max(counts.values()),
        "duplicate_ratio": duplicate_count / len(ngrams),
        "top": [
            {"text": " ".join(ngram), "count": count}
            for ngram, count in counts.most_common(5)
            if count > 1
        ],
    }


def guidance_leakage_matches(
    transcript_words: list[str], guidance_texts: tuple[str, ...], n: int = 4
) -> list[str]:
    if len(transcript_words) < n:
        return []
    transcript_ngrams = {
        tuple(transcript_words[index : index + n])
        for index in range(len(transcript_words) - n + 1)
    }
    matches: set[tuple[str, ...]] = set()
    for guidance in guidance_texts:
        guidance_words = normalized_words(guidance)
        for index in range(len(guidance_words) - n + 1):
            ngram = tuple(guidance_words[index : index + n])
            if ngram in transcript_ngrams:
                matches.add(ngram)
    return [" ".join(match) for match in sorted(matches)]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _word_rate_evidence(word_rate: float, speech_duration_sec: float) -> float:
    """Return a broad plausibility score, not a preferred speaking style score."""
    if speech_duration_sec < 8.0:
        return 1.0
    if word_rate < 0.25:
        return _clamp01(word_rate / 0.25)
    if word_rate <= 3.1:
        return 1.0
    return _clamp01(3.1 / max(word_rate, 1e-9))


def _audio_evidence(audio_health: dict[str, object]) -> float:
    peak_dbfs = float(audio_health.get("peak_dbfs", -35.0))
    clipped_pct = max(0.0, float(audio_health.get("clipped_sample_pct", 0.0)))
    level_separation_db = float(audio_health.get("level_separation_db", 6.0))
    vad_speech_sec = max(0.0, float(audio_health.get("vad_speech_sec", 0.0)))

    if peak_dbfs < -48.0:
        level_score = 0.0
    elif peak_dbfs < -30.0:
        level_score = (peak_dbfs + 48.0) / 18.0
    else:
        # Near-full-scale peaks are healthy when the samples are not clipped.
        # Clipping is measured independently below.
        level_score = 1.0

    separation_score = _clamp01((level_separation_db - 1.0) / 11.0)
    speech_score = _clamp01(vad_speech_sec / 2.0)
    clipping_score = _clamp01(1.0 - clipped_pct / 1.0)
    return _clamp01(
        0.42 * level_score
        + 0.28 * separation_score
        + 0.18 * clipping_score
        + 0.12 * speech_score
    )


def refresh_quality_score(
    report: QualityReport,
    *,
    role_confidence: float | None = None,
) -> float:
    """Recalculate a call-specific evidence score from measurable runtime signals.

    This deliberately estimates analysis confidence rather than claiming human-Gold
    word accuracy.  It can be refreshed after speaker and role evidence is added by
    the pipeline, so review findings no longer collapse unrelated calls to 0.78.
    """
    metrics = report.metrics
    probability_count = int(metrics.get("word_probability_count", 0) or 0)
    mean_probability = metrics.get("mean_word_probability")
    if probability_count and isinstance(mean_probability, (int, float)):
        acoustic_support = _clamp01(float(mean_probability))
        low_confidence_ratio = _clamp01(
            float(metrics.get("low_confidence_word_ratio", 1.0))
        )
        strong_word_share = 1.0 - low_confidence_ratio
    else:
        # Missing token probabilities are unknown evidence, never implicit 100%.
        acoustic_support = 0.5
        strong_word_share = 0.5

    language_support = _clamp01(float(metrics.get("language_probability", 0.5)))
    word_rate = max(0.0, float(metrics.get("words_per_speech_second", 0.0)))
    speech_duration = max(0.0, float(metrics.get("speech_duration_sec", 0.0)))
    rate_support = _word_rate_evidence(word_rate, speech_duration)
    repetition = metrics.get("repetition")
    duplicate_ratio = (
        float(repetition.get("duplicate_ratio", 0.0))
        if isinstance(repetition, dict)
        else 0.0
    )
    repetition_support = _clamp01(1.0 - duplicate_ratio / 0.12)

    transcript_score = _clamp01(
        0.56 * acoustic_support
        + 0.22 * strong_word_share
        + 0.10 * language_support
        + 0.07 * rate_support
        + 0.05 * repetition_support
    )

    audio_health = metrics.get("audio_health")
    audio_score = (
        _audio_evidence(audio_health) if isinstance(audio_health, dict) else None
    )
    base_score = (
        0.84 * transcript_score + 0.16 * audio_score
        if audio_score is not None
        else transcript_score
    )

    attribution = metrics.get("speaker_attribution")
    attribution_score: float | None = None
    if isinstance(attribution, dict):
        attribution_score = _clamp01(
            float(attribution.get("reliable_attribution_ratio", 0.0))
        )
        role_score = _clamp01(role_confidence if role_confidence is not None else 0.5)
        base_score = (
            0.78 * base_score + 0.14 * attribution_score + 0.08 * role_score
        )
        metrics["role_identity_confidence"] = round(role_score, 4)

    critical_count = sum(finding.severity == "critical" for finding in report.findings)
    warning_count = sum(finding.severity == "warning" for finding in report.findings)
    finding_penalty = min(0.35, critical_count * 0.10) + min(
        0.12, warning_count * 0.02
    )
    score = round(_clamp01(base_score - finding_penalty), 4)
    metrics["confidence_components"] = {
        "transcript": round(transcript_score, 4),
        "audio": round(audio_score, 4) if audio_score is not None else None,
        "speaker_attribution": (
            round(attribution_score, 4) if attribution_score is not None else None
        ),
        "role_identity": (
            round(_clamp01(role_confidence), 4)
            if role_confidence is not None
            else None
        ),
        "finding_penalty": round(finding_penalty, 4),
        "kind": "runtime_evidence_not_human_gold_accuracy",
    }
    report.score = score
    return score


class QualityGate:
    PROMPT_LEAKAGE_PATTERNS = (
        "eşidilməyən sözü təxmin",
        "şirkət kontakt-dır",
        "məhsul və filial adlarını",
        "telefon nömrələrini məbləğləri və tarixləri",
        "filial adlarını pildirəm",
    )

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def evaluate(
        self,
        transcript: TranscriptPass,
        attempt: str = "primary",
        audio_profile: AudioProfile | None = None,
        guidance_texts: tuple[str, ...] = (),
        diarization: DiarizationResult | None = None,
    ) -> QualityReport:
        thresholds = self.thresholds
        findings: list[QualityFinding] = []
        words = normalized_words(transcript.text)
        repetition = repetition_metrics(words, thresholds.repetition_ngram_size)
        entropy = lexical_entropy_ratio(words)
        probabilities = [word.probability for word in transcript.words]
        low_count = sum(
            probability < thresholds.low_word_probability for probability in probabilities
        )
        low_ratio = low_count / max(1, len(probabilities))
        mean_probability = (
            sum(probabilities) / len(probabilities) if probabilities else None
        )
        speech_duration = max(transcript.speech_duration_sec, 1e-6)
        word_rate = len(words) / speech_duration

        metrics: dict[str, object] = {
            "word_count": len(words),
            "word_probability_count": len(probabilities),
            "language_probability": round(
                _clamp01(transcript.language_probability), 4
            ),
            "speech_duration_sec": round(transcript.speech_duration_sec, 4),
            "words_per_speech_second": round(word_rate, 4),
            "lexical_entropy_ratio": round(entropy, 4),
            "mean_word_probability": (
                round(mean_probability, 4) if mean_probability is not None else None
            ),
            "low_confidence_word_count": low_count,
            "low_confidence_word_ratio": round(low_ratio, 4),
            "repetition": {
                "max_count": repetition["max_count"],
                "duplicate_ratio": round(float(repetition["duplicate_ratio"]), 4),
                "top": repetition["top"],
            },
            "uncertainty_regions": confidence_regions(
                transcript.words, audio_duration_sec=transcript.audio_duration_sec
            ),
        }

        if audio_profile is not None:
            metrics["audio_health"] = {
                "peak_dbfs": audio_profile.peak_dbfs,
                "clipped_sample_pct": audio_profile.clipped_sample_pct,
                "vad_speech_sec": audio_profile.vad_speech_sec,
                "vad_speech_pct": audio_profile.vad_speech_pct,
                "level_separation_db": audio_profile.level_separation_db,
            }
            if audio_profile.vad_speech_sec < 0.8:
                findings.append(
                    QualityFinding(
                        code="NO_RELIABLE_SPEECH",
                        severity="critical",
                        message="The input contains too little reliable speech for transcription.",
                        evidence={"vad_speech_sec": audio_profile.vad_speech_sec},
                    )
                )
            if audio_profile.peak_dbfs < -35.0:
                findings.append(
                    QualityFinding(
                        code="VERY_LOW_SIGNAL",
                        severity="critical",
                        message="The recording level is too low for dependable ASR.",
                        evidence={"peak_dbfs": audio_profile.peak_dbfs},
                    )
                )
            if audio_profile.clipped_sample_pct >= 1.0:
                findings.append(
                    QualityFinding(
                        code="SEVERE_CLIPPING",
                        severity="critical",
                        message="A substantial part of the waveform is clipped.",
                        evidence={
                            "clipped_sample_pct": audio_profile.clipped_sample_pct
                        },
                    )
                )
            elif audio_profile.clipped_sample_pct >= 0.1:
                findings.append(
                    QualityFinding(
                        code="AUDIO_CLIPPING",
                        severity="warning",
                        message="The waveform contains audible clipping risk.",
                        evidence={
                            "clipped_sample_pct": audio_profile.clipped_sample_pct
                        },
                    )
                )
            if (
                audio_profile.vad_speech_sec >= 3.0
                and audio_profile.level_separation_db < 6.0
            ):
                findings.append(
                    QualityFinding(
                        code="WEAK_SPEECH_NOISE_SEPARATION",
                        severity="warning",
                        message="Speech and non-speech levels are poorly separated.",
                        evidence={
                            "level_separation_db": audio_profile.level_separation_db
                        },
                    )
                )

        if diarization is not None:
            overlap_ratio = diarization.overlap_duration_sec / max(
                transcript.speech_duration_sec, 1e-6
            )
            metrics["speaker_health"] = {
                "strategy": diarization.strategy,
                "speaker_count": len(diarization.speaker_durations_sec),
                "overlap_duration_sec": diarization.overlap_duration_sec,
                "overlap_speech_ratio": round(overlap_ratio, 4),
            }
            if not diarization.turns:
                findings.append(
                    QualityFinding(
                        code="SPEAKER_DIARIZATION_FAILED",
                        severity="critical",
                        message="No reliable speaker turns were produced.",
                    )
                )
            elif diarization.strategy != "stereo_channels":
                if overlap_ratio >= thresholds.overlap_critical_ratio:
                    findings.append(
                        QualityFinding(
                            code="HIGH_SPEAKER_OVERLAP",
                            severity="critical",
                            message="Too much mono speech overlaps for reliable attribution.",
                            evidence={"overlap_speech_ratio": round(overlap_ratio, 4)},
                        )
                    )
                elif overlap_ratio >= thresholds.overlap_warning_ratio:
                    findings.append(
                        QualityFinding(
                            code="HIGH_SPEAKER_OVERLAP",
                            severity="warning",
                            message="Speaker attribution is less reliable in overlap regions.",
                            evidence={"overlap_speech_ratio": round(overlap_ratio, 4)},
                        )
                    )
        if (
            int(repetition["max_count"]) >= thresholds.repetition_max_count
            or float(repetition["duplicate_ratio"]) >= thresholds.repetition_duplicate_ratio
        ):
            findings.append(
                QualityFinding(
                    code="REPETITION_HALLUCINATION",
                    severity="critical",
                    message="Transcript contains implausible repeated phrase sequences.",
                    evidence=metrics["repetition"],
                )
            )

        segment_failures = []
        for segment in transcript.segments:
            segment_repetition = repetition_metrics(
                normalized_words(segment.text), thresholds.repetition_ngram_size
            )
            if int(segment_repetition["max_count"]) >= thresholds.segment_repetition_max_count:
                segment_failures.append(
                    {
                        "start": segment.start,
                        "end": segment.end,
                        "max_count": segment_repetition["max_count"],
                    }
                )
        if segment_failures and not any(
            finding.code == "REPETITION_HALLUCINATION" for finding in findings
        ):
            findings.append(
                QualityFinding(
                    code="SEGMENT_REPETITION",
                    severity="critical",
                    message="At least one segment contains a repeated phrase loop.",
                    evidence={"segments": segment_failures},
                )
            )

        if len(words) >= 40 and entropy < thresholds.lexical_entropy_critical:
            findings.append(
                QualityFinding(
                    code="LOW_LEXICAL_ENTROPY",
                    severity="critical",
                    message="Transcript vocabulary diversity is too low for its length.",
                    evidence={"ratio": round(entropy, 4)},
                )
            )

        lowered = " ".join(words)
        leaked = [pattern for pattern in self.PROMPT_LEAKAGE_PATTERNS if pattern in lowered]
        leaked.extend(guidance_leakage_matches(words, guidance_texts))
        leaked = sorted(set(leaked))
        if leaked:
            findings.append(
                QualityFinding(
                    code="PROMPT_LEAKAGE",
                    severity="critical",
                    message="ASR guidance text appears to have leaked into the transcript.",
                    evidence={"matches": leaked},
                )
            )

        if low_ratio >= thresholds.low_confidence_critical_ratio:
            findings.append(
                QualityFinding(
                    code="LOW_WORD_CONFIDENCE",
                    severity="critical",
                    message="Too many decoded words have weak acoustic support.",
                    evidence={"ratio": round(low_ratio, 4)},
                )
            )
        elif low_ratio >= thresholds.low_confidence_warning_ratio:
            findings.append(
                QualityFinding(
                    code="LOW_WORD_CONFIDENCE",
                    severity="warning",
                    message="A meaningful share of words require verification.",
                    evidence={"ratio": round(low_ratio, 4)},
                )
            )

        if mean_probability is not None and mean_probability < thresholds.mean_probability_warning:
            findings.append(
                QualityFinding(
                    code="WEAK_MEAN_ACOUSTIC_SUPPORT",
                    severity="warning",
                    message="Mean word probability is below the preferred threshold.",
                    evidence={"mean_probability": round(mean_probability, 4)},
                )
            )

        if transcript.speech_duration_sec >= 8:
            if word_rate < thresholds.words_per_speech_second_min:
                findings.append(
                    QualityFinding(
                        code="TRANSCRIPT_UNDERRUN",
                        severity="warning",
                        message="Too little text was produced for the detected speech duration.",
                        evidence={"words_per_second": round(word_rate, 4)},
                    )
                )
            elif word_rate > thresholds.words_per_speech_second_max:
                findings.append(
                    QualityFinding(
                        code="TRANSCRIPT_OVERRUN",
                        severity="critical",
                        message="Text density is implausibly high for the detected speech duration.",
                        evidence={"words_per_second": round(word_rate, 4)},
                    )
                )

        critical_count = sum(finding.severity == "critical" for finding in findings)
        warning_count = sum(finding.severity == "warning" for finding in findings)
        retryable_codes = {
            "REPETITION_HALLUCINATION",
            "SEGMENT_REPETITION",
            "LOW_LEXICAL_ENTROPY",
            "PROMPT_LEAKAGE",
            "TRANSCRIPT_OVERRUN",
        }
        has_retryable_failure = any(
            finding.severity == "critical" and finding.code in retryable_codes
            for finding in findings
        )
        if attempt == "primary" and has_retryable_failure:
            decision = "retry_required"
        elif critical_count:
            decision = "review_required"
        elif warning_count >= 2:
            decision = "review_required"
        else:
            decision = "accepted"

        report = QualityReport(
            decision=decision,
            score=0.0,
            metrics=metrics,
            findings=findings,
        )
        refresh_quality_score(report)
        return report
