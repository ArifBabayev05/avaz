from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .audio import AudioInspector
from .models import AudioProfile


def signal_findings(profile: AudioProfile) -> list[str]:
    findings: list[str] = []
    if profile.vad_speech_sec < 0.8:
        findings.append("TOO_LITTLE_SPEECH")
    if profile.peak_dbfs < -35.0:
        findings.append("VERY_LOW_LEVEL")
    if profile.clipped_sample_pct >= 1.0:
        findings.append("CLIPPING_CRITICAL")
    elif profile.clipped_sample_pct >= 0.1:
        findings.append("CLIPPING_WARNING")
    if profile.vad_speech_sec >= 3.0 and profile.level_separation_db < 6.0:
        findings.append("LOW_LEVEL_SEPARATION")
    return findings


def speech_density_tier(profile: AudioProfile) -> str:
    if profile.vad_speech_pct >= 80.0:
        return "high_speech_density"
    if profile.vad_speech_pct >= 55.0:
        return "medium_speech_density"
    return "low_speech_density"


def _metadata_findings(
    prediction: dict,
    *,
    call_id: str,
    source_id: str,
    profile: AudioProfile,
    tolerance_sec: float = 0.01,
) -> list[str]:
    findings: list[str] = []
    audio = prediction.get("audio", {})
    if str(prediction.get("source_id", "")) != source_id:
        findings.append("SOURCE_ID_MISMATCH")
    if str(prediction.get("call_id", "")) != call_id:
        findings.append("CALL_ID_MISMATCH")
    if str(audio.get("path", "")) != f"packet://{call_id}":
        findings.append("PACKET_PATH_MISMATCH")
    duration = float(audio.get("duration_sec", -1.0))
    if abs(duration - profile.duration_sec) > tolerance_sec:
        findings.append("DURATION_MISMATCH")
    speech = float(audio.get("vad_speech_sec", -1.0))
    if speech < 0.0 or speech > duration + tolerance_sec:
        findings.append("INVALID_VAD_DURATION")
    return findings


def _clamp_interval(start: object, end: object, duration: float) -> tuple[float, float]:
    raw_start = float(start or 0.0)
    raw_end = float(end if end is not None else raw_start)
    bounded_start = max(0.0, min(duration, raw_start))
    bounded_end = max(bounded_start, min(duration, raw_end))
    return round(bounded_start, 3), round(bounded_end, 3)


def clamp_prediction_timestamps(prediction: dict, duration_sec: float) -> int:
    if duration_sec <= 0:
        raise ValueError("Audio duration must be positive")
    changed = 0
    transcript = prediction.setdefault("transcript", {})
    for segment in transcript.get("segments", []):
        words = segment.get("words", [])
        for word in words:
            start, end = _clamp_interval(
                word.get("start", 0.0), word.get("end"), duration_sec
            )
            if start != float(word.get("start", 0.0)) or end != float(
                word.get("end", word.get("start", 0.0))
            ):
                word["timing_clamped_to_audio"] = True
                changed += 1
            word["start"] = start
            word["end"] = end
        if words:
            segment["start"] = min(float(word["start"]) for word in words)
            segment["end"] = max(float(word["end"]) for word in words)
        else:
            segment["start"], segment["end"] = _clamp_interval(
                segment.get("start", 0.0), segment.get("end"), duration_sec
            )
    transcript["audio_duration_sec"] = round(duration_sec, 3)

    diarization = prediction.get("diarization")
    if isinstance(diarization, dict):
        for turn in diarization.get("turns", []):
            turn["start"], turn["end"] = _clamp_interval(
                turn.get("start", 0.0), turn.get("end"), duration_sec
            )
        intervals: list[list[float]] = []
        for interval in diarization.get("overlap_intervals", []):
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                continue
            start, end = _clamp_interval(interval[0], interval[1], duration_sec)
            if end > start:
                intervals.append([start, end])
        diarization["overlap_intervals"] = intervals
        diarization["overlap_duration_sec"] = round(
            sum(end - start for start, end in intervals), 3
        )

    alignment = prediction.get("ensemble", {}).get("alignment")
    if not isinstance(alignment, dict):
        alignment = prediction.setdefault("alignment", {})
    alignment["timing_clamped_to_audio_count"] = int(
        alignment.get("timing_clamped_to_audio_count", 0)
    ) + changed
    return changed


def synchronize_prediction_directory(
    packet_dir: str | Path,
    prediction_dir: str | Path,
    *,
    inspector: AudioInspector | None = None,
) -> dict:
    packet_root = Path(packet_dir)
    prediction_root = Path(prediction_dir)
    manifest = json.loads(
        (packet_root / "tasks.json").read_text(encoding="utf-8")
    )
    inspect_audio = inspector or AudioInspector()
    rows: list[dict] = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        prediction_path = prediction_root / f"{call_id}.json"
        if not prediction_path.is_file():
            raise ValueError(f"Prediction directory is missing {call_id}.json")
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        if str(prediction.get("source_id", "")) != source_id:
            raise ValueError(f"Prediction source mismatch for {call_id}")
        audio_path = packet_root / str(call["audio_file"])
        profile = inspect_audio.inspect(audio_path)
        prediction["call_id"] = call_id
        prediction["audio"] = {
            **asdict(profile),
            "path": f"packet://{call_id}",
        }
        timing_changes = clamp_prediction_timestamps(
            prediction, profile.duration_sec
        )
        temporary = prediction_path.with_name(
            f".{prediction_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(prediction, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(prediction_path)
        rows.append(
            {
                "call_id": call_id,
                "duration_sec": profile.duration_sec,
                "timing_clamped_count": timing_changes,
            }
        )
    return {
        "schema_version": 1,
        "call_count": len(rows),
        "timing_clamped_count": sum(
            int(row["timing_clamped_count"]) for row in rows
        ),
        "calls": rows,
    }


def audit_packet_audio(
    packet_dir: str | Path,
    *,
    inspector: AudioInspector | None = None,
) -> dict:
    root = Path(packet_dir)
    manifest = json.loads((root / "tasks.json").read_text(encoding="utf-8"))
    inspect_audio = inspector or AudioInspector()
    calls: list[dict] = []
    tier_counts: Counter[str] = Counter()
    finding_counts: Counter[str] = Counter()
    metadata_finding_counts: Counter[str] = Counter()

    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        audio_path = root / str(call["audio_file"])
        if not audio_path.is_file():
            raise ValueError(f"Packet audio is unavailable for {call_id}")
        profile = inspect_audio.inspect(audio_path)
        findings = signal_findings(profile)
        tier = speech_density_tier(profile)
        tier_counts[tier] += 1
        finding_counts.update(findings)

        prediction_findings: dict[str, list[str]] = {}
        for model, relative_path in call.get("prediction_files", {}).items():
            prediction_path = root / str(relative_path)
            if not prediction_path.is_file():
                current = ["PREDICTION_FILE_MISSING"]
            else:
                prediction = json.loads(
                    prediction_path.read_text(encoding="utf-8")
                )
                current = _metadata_findings(
                    prediction,
                    call_id=call_id,
                    source_id=source_id,
                    profile=profile,
                )
            prediction_findings[str(model)] = current
            metadata_finding_counts.update(current)

        calls.append(
            {
                "call_id": call_id,
                "audio": asdict(profile),
                "speech_density_tier": tier,
                "signal_findings": findings,
                "signal_gate_passed": not findings,
                "prediction_metadata_findings": prediction_findings,
                "prediction_metadata_consistent": not any(
                    prediction_findings.values()
                ),
            }
        )

    return {
        "schema_version": 1,
        "report_type": "private_packet_audio_signal_and_metadata_audit",
        "packet_call_count": len(calls),
        "signal_gate_passed_count": sum(
            bool(call["signal_gate_passed"]) for call in calls
        ),
        "prediction_metadata_consistent_count": sum(
            bool(call["prediction_metadata_consistent"]) for call in calls
        ),
        "speech_density_tier_counts": dict(sorted(tier_counts.items())),
        "signal_finding_counts": dict(sorted(finding_counts.items())),
        "metadata_finding_counts": dict(sorted(metadata_finding_counts.items())),
        "calls": calls,
        "note": (
            "Signal gates and speech density validate packet coverage and metadata. "
            "They do not prove that speech is human-intelligible or that a transcript "
            "is correct; those claims require blind human Gold."
        ),
    }
