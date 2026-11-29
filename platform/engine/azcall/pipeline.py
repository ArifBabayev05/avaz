from __future__ import annotations

import gc
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .audio import AudioInspector
from .diarization import SpeakerDiarizer, interval_duration
from .models import PipelineResult, QualityFinding, QualityReport, TranscriptPass
from .quality import QualityGate, refresh_quality_score
from .roles import (
    apply_role_mapping,
    infer_roles,
    role_confidence,
    speaker_attribution_metrics,
)
from .transcription import WhisperTranscriber
from .voice_roles import (
    LocalSpeakerEmbedder,
    VoiceRoleMatch,
    VoiceRoleThresholds,
    match_enrollment_to_call,
    match_voiceprint_to_call,
    voice_match_confidence,
)
from .voiceprint_store import speaker_embedding_model_id


PIPELINE_VERSION = "0.6.4"


@dataclass(slots=True)
class PipelineConfig:
    segmentation_model: str
    embedding_model: str
    whisper_model: str = "turbo"
    fallback_whisper_model: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    resampler: str = "linear"
    cpu_threads: int = 16
    diarization_threads: int = 8
    num_speakers: int = 2
    overlap_probability_threshold: float | None = None
    context_prompt: str | None = (
        "Azərbaycan dili. Call center danışığı. Terminlər: müraciət, filial, "
        "əməliyyat, müqavilə, balans, ödəniş, kredit, taksit."
    )
    hotwords: str | None = (
        "müraciət, filial, əməliyyat, müqavilə, balans, ödəniş, kredit, taksit"
    )
    force_retry: bool = False
    enable_selective_repair: bool = False
    voice_min_similarity: float = 0.65
    voice_min_margin: float = 0.12
    voice_min_query_sec: float = 6.0
    voice_min_enrollment_sec: float = 6.0
    require_verified_roles: bool = True
    allowed_sample_rates: tuple[int, ...] | None = None


def _content_id(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def infer_operator_name(path: str | Path) -> str | None:
    match = re.search(r"\[([^\]]+)\]", Path(path).name)
    return match.group(1).strip() if match else None


def _report_summary(name: str, transcript: TranscriptPass, report: QualityReport) -> dict:
    return {
        "name": name,
        "elapsed_sec": transcript.elapsed_sec,
        "word_count": report.metrics.get("word_count", 0),
        "decision": report.decision,
        "quality_score": report.score,
        "critical_codes": [
            finding.code for finding in report.findings if finding.severity == "critical"
        ],
        "warning_codes": [
            finding.code for finding in report.findings if finding.severity == "warning"
        ],
        "metrics": report.metrics,
        "metadata": transcript.metadata,
    }


def _pass_rank(transcript: TranscriptPass, report: QualityReport) -> tuple:
    repetition = report.metrics.get("repetition", {})
    hard_failure_codes = {
        "REPETITION_HALLUCINATION",
        "SEGMENT_REPETITION",
        "LOW_LEXICAL_ENTROPY",
        "PROMPT_LEAKAGE",
        "TRANSCRIPT_OVERRUN",
    }
    hard_failure_count = sum(
        finding.severity == "critical" and finding.code in hard_failure_codes
        for finding in report.findings
    )
    low_confidence = float(report.metrics.get("low_confidence_word_ratio", 1.0))
    mean_probability = report.metrics.get("mean_word_probability")
    return (
        -hard_failure_count,
        -report.critical_count,
        -int(repetition.get("max_count", 0)),
        -low_confidence,
        float(mean_probability) if mean_probability is not None else 0.0,
        -float(repetition.get("duplicate_ratio", 0.0)),
        report.score,
        len(transcript.words),
    )


class AzCallPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.inspector = AudioInspector()
        self.diarizer = SpeakerDiarizer(
            segmentation_model=config.segmentation_model,
            embedding_model=config.embedding_model,
            num_speakers=config.num_speakers,
            num_threads=config.diarization_threads,
            overlap_probability_threshold=config.overlap_probability_threshold,
        )
        self.transcriber = WhisperTranscriber(
            model_name=config.whisper_model,
            device=config.device,
            compute_type=config.compute_type,
            cpu_threads=config.cpu_threads,
            resampler=config.resampler,
        )
        self._active_whisper_model = config.whisper_model
        self.quality_gate = QualityGate()
        self._voice_embedder: LocalSpeakerEmbedder | None = None
        self.voiceprint_model_id = speaker_embedding_model_id(
            config.embedding_model
        )

    def _transcriber_for(self, model_name: str) -> WhisperTranscriber:
        current = getattr(self, "transcriber", None)
        active_model = getattr(
            self, "_active_whisper_model", self.config.whisper_model
        )
        if current is not None and active_model == model_name:
            return current
        if current is not None:
            self.transcriber = None
            del current
            gc.collect()
        self.transcriber = WhisperTranscriber(
            model_name=model_name,
            device=self.config.device,
            compute_type=self.config.compute_type,
            cpu_threads=self.config.cpu_threads,
            resampler=self.config.resampler,
        )
        self._active_whisper_model = model_name
        return self.transcriber

    def _operator_voice_match(
        self,
        call_path: str | Path,
        diarization,
        *,
        enrollment_path: str | Path | None = None,
        enrollment_voiceprint: np.ndarray | None = None,
    ) -> VoiceRoleMatch:
        thresholds = VoiceRoleThresholds(
            min_similarity=self.config.voice_min_similarity,
            min_margin=self.config.voice_min_margin,
            min_query_sec=self.config.voice_min_query_sec,
            min_enrollment_sec=self.config.voice_min_enrollment_sec,
        )
        if getattr(self, "_voice_embedder", None) is None:
            self._voice_embedder = LocalSpeakerEmbedder(
                self.config.embedding_model,
                num_threads=self.config.diarization_threads,
            )
        try:
            if enrollment_voiceprint is not None:
                return match_voiceprint_to_call(
                    self._voice_embedder,
                    enrollment_voiceprint,
                    call_path,
                    diarization,
                    thresholds,
                )
            if enrollment_path is None:
                raise ValueError("Operator voice enrollment is missing")
            return match_enrollment_to_call(
                self._voice_embedder,
                enrollment_path,
                call_path,
                diarization,
                thresholds,
            )
        except (OSError, ValueError):
            return VoiceRoleMatch(
                decision="review_required",
                selected_speaker=None,
                reasons=("VOICE_MATCH_UNAVAILABLE",),
                similarities={},
                margin=0.0,
                thresholds=thresholds,
            )

    def process(
        self,
        audio_path: str | Path,
        operator_name: str | None = None,
        operator_enrollment_path: str | Path | None = None,
        operator_voiceprint: np.ndarray | None = None,
        operator_channel: int | None = None,
    ) -> PipelineResult:
        if operator_channel not in {None, 0, 1}:
            raise ValueError("operator_channel must be 0 or 1")
        if operator_channel is not None and (
            operator_enrollment_path is not None or operator_voiceprint is not None
        ):
            raise ValueError(
                "Provide either operator_channel or an operator voice identity"
            )
        path = Path(audio_path)
        profile = self.inspector.inspect(path)
        if (
            self.config.allowed_sample_rates is not None
            and profile.sample_rate_hz not in self.config.allowed_sample_rates
        ):
            raise ValueError(
                f"Unsupported sample rate {profile.sample_rate_hz}; "
                f"allowed={self.config.allowed_sample_rates}"
            )

        diarization = self.diarizer.process(path)
        speech_duration = interval_duration(
            [(turn.start, turn.end) for turn in diarization.turns]
        )
        primary_transcriber = self._transcriber_for(self.config.whisper_model)
        primary = primary_transcriber.primary(
            path,
            audio_duration_sec=profile.duration_sec,
            speech_duration_sec=speech_duration,
            context_prompt=self.config.context_prompt,
            diarization=diarization,
        )
        primary_report = self.quality_gate.evaluate(
            primary,
            attempt="primary",
            audio_profile=profile,
            diarization=diarization,
            guidance_texts=(self.config.context_prompt,)
            if self.config.context_prompt
            else (),
        )
        candidates: list[tuple[TranscriptPass, QualityReport]] = [
            (primary, primary_report)
        ]

        if self.config.force_retry or primary_report.decision == "retry_required":
            retry = primary_transcriber.retry(
                path,
                audio_duration_sec=profile.duration_sec,
                speech_duration_sec=speech_duration,
                diarization=diarization,
                hotwords=self.config.hotwords,
            )
            retry_report = self.quality_gate.evaluate(
                retry,
                attempt="retry",
                audio_profile=profile,
                diarization=diarization,
                guidance_texts=(self.config.hotwords,) if self.config.hotwords else (),
            )
            candidates.append((retry, retry_report))
        elif (
            self.config.enable_selective_repair
            and primary_report.decision == "review_required"
        ):
            regions = primary_report.metrics.get("uncertainty_regions", [])
            if isinstance(regions, list) and regions:
                repair = primary_transcriber.selective_repair(
                    path,
                    primary,
                    regions,
                    diarization,
                    hotwords=self.config.hotwords,
                )
                repair_report = self.quality_gate.evaluate(
                    repair,
                    attempt="selective_repair",
                    audio_profile=profile,
                    diarization=diarization,
                    guidance_texts=(self.config.hotwords,)
                    if self.config.hotwords
                    else (),
                )
                candidates.append((repair, repair_report))

        selected, selected_report = max(
            candidates,
            key=lambda candidate: _pass_rank(candidate[0], candidate[1]),
        )
        fallback_codes = {
            finding.code
            for finding in selected_report.findings
            if finding.severity == "critical"
        }
        if (
            self.config.fallback_whisper_model
            and "LOW_WORD_CONFIDENCE" in fallback_codes
        ):
            del primary_transcriber
            fallback_transcriber = self._transcriber_for(
                self.config.fallback_whisper_model
            )
            fallback = fallback_transcriber.primary(
                path,
                audio_duration_sec=profile.duration_sec,
                speech_duration_sec=speech_duration,
                context_prompt=self.config.context_prompt,
                diarization=diarization,
            )
            fallback.name = "model_fallback"
            fallback_report = self.quality_gate.evaluate(
                fallback,
                attempt="model_fallback",
                audio_profile=profile,
                diarization=diarization,
                guidance_texts=(self.config.context_prompt,)
                if self.config.context_prompt
                else (),
            )
            candidates.append((fallback, fallback_report))
            selected, selected_report = max(
                candidates,
                key=lambda candidate: _pass_rank(candidate[0], candidate[1]),
            )
        resolved_operator = operator_name or infer_operator_name(path)
        role_mapping, role_scores = infer_roles(
            selected, diarization, operator_name=resolved_operator
        )
        attribution_metrics = speaker_attribution_metrics(selected)
        selected_report.metrics["speaker_attribution"] = attribution_metrics
        if attribution_metrics["ambiguous_overlap_words"]:
            selected_report.findings.append(
                QualityFinding(
                    code="AMBIGUOUS_OVERLAP_ATTRIBUTION",
                    severity="warning",
                    message=(
                        "Mono overlap contains words that cannot be assigned to one "
                        "speaker without a dedicated channel or human review."
                    ),
                    evidence=attribution_metrics,
                )
            )
            selected_report.decision = "review_required"
        if attribution_metrics["unassigned_words"]:
            selected_report.findings.append(
                QualityFinding(
                    code="UNASSIGNED_SPEAKER_WORDS",
                    severity="warning",
                    message=(
                        "Some decoded words fall outside reliable diarization turns "
                        "and were left without a role."
                    ),
                    evidence=attribution_metrics,
                )
            )
            selected_report.decision = "review_required"
        lexical_role_mapping = dict(role_mapping)
        resolved_role_confidence = role_confidence(role_scores)
        role_source = "lexical"
        voice_match: VoiceRoleMatch | None = None
        if operator_enrollment_path is not None and operator_voiceprint is not None:
            raise ValueError("Provide either enrollment audio or an in-memory voiceprint")
        if operator_channel is not None:
            if diarization.strategy != "stereo_channels":
                raise ValueError(
                    "operator_channel requires true separated stereo channels"
                )
            role_mapping = {
                speaker: (
                    "operator" if speaker == operator_channel else "customer"
                )
                for speaker in sorted(diarization.speaker_durations_sec)
            }
            apply_role_mapping(selected, role_mapping, resolved_operator)
            resolved_role_confidence = 1.0
            role_source = "pbx_channel"
        elif operator_enrollment_path is not None or operator_voiceprint is not None:
            if operator_enrollment_path is not None and not resolved_operator:
                raise ValueError(
                    "operator_name is required with an operator voice enrollment"
                )
            voice_match = self._operator_voice_match(
                path,
                diarization,
                enrollment_path=operator_enrollment_path,
                enrollment_voiceprint=operator_voiceprint,
            )
            if (
                voice_match.decision == "accepted"
                and voice_match.selected_speaker is not None
            ):
                role_mapping = {
                    speaker: (
                        "operator"
                        if speaker == voice_match.selected_speaker
                        else "customer"
                    )
                    for speaker in sorted(diarization.speaker_durations_sec)
                }
                apply_role_mapping(selected, role_mapping, resolved_operator)
                resolved_role_confidence = voice_match_confidence(voice_match)
                role_source = "operator_voiceprint"
            else:
                selected_report.findings.append(
                    QualityFinding(
                        code="OPERATOR_VOICE_MISMATCH",
                        severity="warning",
                        message=(
                            "The expected operator enrollment did not clear local "
                            "voice similarity and margin gates."
                        ),
                        evidence=voice_match.to_dict(),
                    )
                )
                selected_report.decision = "review_required"
        if (
            self.config.require_verified_roles
            and role_source not in {"pbx_channel", "operator_voiceprint"}
        ):
            role_mapping = {
                speaker: f"speaker_{speaker}"
                for speaker in sorted(diarization.speaker_durations_sec)
            }
            apply_role_mapping(selected, role_mapping)
            resolved_role_confidence = 0.0
            role_source = "unverified"
            selected_report.findings.append(
                QualityFinding(
                    code="ROLE_IDENTITY_UNVERIFIED",
                    severity="warning",
                    message=(
                        "Operator/customer identity was not proven by PBX channel "
                        "metadata or an accepted operator voiceprint."
                    ),
                    evidence={"lexical_candidate_mapping": lexical_role_mapping},
                )
            )
            selected_report.decision = "review_required"
        if resolved_role_confidence < 0.55:
            selected_report.findings.append(
                QualityFinding(
                    code="ROLE_ATTRIBUTION_UNCERTAIN",
                    severity="warning",
                    message="Operator/customer role attribution needs verification.",
                    evidence={
                        "confidence": resolved_role_confidence,
                        "speaker_scores": role_scores,
                    },
                )
            )
            selected_report.decision = "review_required"
        refresh_quality_score(
            selected_report,
            role_confidence=resolved_role_confidence,
        )
        attempts = [
            _report_summary(transcript.name, transcript, report)
            for transcript, report in candidates
        ]
        selected_attempt = next(
            attempt for attempt in attempts if attempt["name"] == selected.name
        )
        selected_attempt["role_scores"] = role_scores
        selected_attempt["role_confidence"] = resolved_role_confidence
        selected_attempt["lexical_role_mapping"] = lexical_role_mapping
        selected_attempt["role_source"] = role_source
        if operator_channel is not None:
            selected_attempt["operator_channel"] = operator_channel
        if voice_match is not None:
            selected_attempt["operator_voice_match"] = voice_match.to_dict()

        return PipelineResult(
            pipeline_version=PIPELINE_VERSION,
            source_id=_content_id(path),
            operator_name=resolved_operator,
            audio=profile,
            diarization=diarization,
            selected_pass=selected.name,
            transcript=selected,
            quality=selected_report,
            role_mapping=role_mapping,
            role_confidence=resolved_role_confidence,
            attempts=attempts,
        )
