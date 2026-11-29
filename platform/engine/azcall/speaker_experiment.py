from __future__ import annotations

import hashlib
from pathlib import Path

from .audio import AudioInspector
from .consensus import evaluate_consensus
from .diarization import interval_duration
from .models import (
    DiarizationResult,
    PipelineResult,
    QualityFinding,
    SpeakerTurn,
)
from .pipeline import PIPELINE_VERSION
from .quality import QualityGate, refresh_quality_score
from .roles import infer_roles, role_confidence, speaker_attribution_metrics
from .transcription import WhisperTranscriber


def _content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def diarization_from_result(result: dict) -> DiarizationResult:
    raw = result.get("diarization", {})
    turns = [
        SpeakerTurn(
            start=float(turn["start"]),
            end=float(turn["end"]),
            speaker=int(turn["speaker"]),
        )
        for turn in raw.get("turns", [])
    ]
    if not turns:
        raise ValueError("Baseline result has no diarization turns")
    return DiarizationResult(
        sample_rate_hz=int(raw["sample_rate_hz"]),
        turns=turns,
        speaker_durations_sec={
            int(speaker): float(duration)
            for speaker, duration in raw.get("speaker_durations_sec", {}).items()
        },
        overlap_intervals=[
            (float(interval[0]), float(interval[1]))
            for interval in raw.get("overlap_intervals", [])
        ],
        overlap_duration_sec=float(raw.get("overlap_duration_sec", 0.0)),
        strategy=str(raw.get("strategy", "model")),
    )


def run_speaker_experiment(
    transcriber: WhisperTranscriber,
    audio_path: str | Path,
    baseline: dict,
    *,
    hotwords: str | None = None,
    max_window_sec: float = 18.0,
    merge_gap_sec: float = 0.35,
    padding_sec: float = 0.25,
) -> dict:
    path = Path(audio_path)
    source_id = _content_id(path)
    if source_id != baseline.get("source_id"):
        raise ValueError("Audio and baseline source_id do not match")
    profile = AudioInspector().inspect(path)
    diarization = diarization_from_result(baseline)
    speech_duration = interval_duration(
        [(turn.start, turn.end) for turn in diarization.turns]
    )
    transcript = transcriber.speaker_conditioned(
        path,
        audio_duration_sec=profile.duration_sec,
        speech_duration_sec=speech_duration,
        diarization=diarization,
        hotwords=hotwords,
        max_window_sec=max_window_sec,
        merge_gap_sec=merge_gap_sec,
        padding_sec=padding_sec,
    )
    quality = QualityGate().evaluate(
        transcript,
        attempt="speaker_conditioned",
        audio_profile=profile,
        diarization=diarization,
        guidance_texts=(hotwords,) if hotwords else (),
    )
    operator_name = baseline.get("operator_name")
    role_mapping, role_scores = infer_roles(
        transcript, diarization, operator_name=operator_name
    )
    quality.metrics["speaker_attribution"] = speaker_attribution_metrics(transcript)
    resolved_role_confidence = role_confidence(role_scores)
    if resolved_role_confidence < 0.55:
        quality.findings.append(
            QualityFinding(
                code="ROLE_ATTRIBUTION_UNCERTAIN",
                severity="warning",
                message="Experimental speaker role attribution needs verification.",
                evidence={"confidence": resolved_role_confidence},
            )
        )
        quality.decision = "review_required"
    refresh_quality_score(quality, role_confidence=resolved_role_confidence)
    result = PipelineResult(
        pipeline_version=f"{PIPELINE_VERSION}-speaker-experiment",
        source_id=source_id,
        operator_name=operator_name,
        audio=profile,
        diarization=diarization,
        selected_pass="speaker_conditioned",
        transcript=transcript,
        quality=quality,
        role_mapping=role_mapping,
        role_confidence=resolved_role_confidence,
        attempts=[
            {
                "name": "speaker_conditioned",
                "elapsed_sec": transcript.elapsed_sec,
                "decision": quality.decision,
                "quality_score": quality.score,
                "role_scores": role_scores,
                "role_confidence": resolved_role_confidence,
                "metadata": transcript.metadata,
            }
        ],
    ).to_dict()
    result["experimental_comparison"] = evaluate_consensus(
        baseline, result
    ).to_dict()
    return result
