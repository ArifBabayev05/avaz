from __future__ import annotations

import hashlib
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ContextClip:
    call_id: str
    audio_path: Path
    source_start: float
    source_end: float


def file_content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def contiguous_runs(
    clips: list[ContextClip], *, max_gap_sec: float, minimum_clips: int = 2
) -> list[list[ContextClip]]:
    if max_gap_sec < 0:
        raise ValueError("Maximum context gap cannot be negative")
    if minimum_clips < 2:
        raise ValueError("A context run must require at least two clips")
    ordered = sorted(clips, key=lambda clip: (clip.source_start, clip.source_end))
    runs: list[list[ContextClip]] = []
    active: list[ContextClip] = []
    active_end = 0.0
    for clip in ordered:
        if clip.source_end <= clip.source_start:
            raise ValueError(f"Invalid source interval for {clip.call_id}")
        if active and clip.source_start - active_end > max_gap_sec:
            if len(active) >= minimum_clips:
                runs.append(active)
            active = []
        active.append(clip)
        active_end = max(active_end, clip.source_end) if len(active) > 1 else clip.source_end
    if len(active) >= minimum_clips:
        runs.append(active)
    return runs


def stitch_pcm_wav(clips: list[ContextClip], destination: Path) -> dict:
    """Reconstruct a source-aligned PCM WAV, verifying every overlap byte."""
    if len(clips) < 2:
        raise ValueError("At least two clips are required for context stitching")
    ordered = sorted(clips, key=lambda clip: (clip.source_start, clip.source_end))
    base = ordered[0].source_start
    source_end = max(clip.source_end for clip in ordered)
    reference_format: tuple[int, int, int, str] | None = None
    loaded: list[tuple[ContextClip, bytes, int]] = []
    for clip in ordered:
        with wave.open(str(clip.audio_path), "rb") as source:
            format_key = (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
                source.getcomptype(),
            )
            if source.getcomptype() != "NONE":
                raise ValueError(f"Compressed WAV is unsupported: {clip.audio_path}")
            if reference_format is None:
                reference_format = format_key
            elif format_key != reference_format:
                raise ValueError("Context clips must share one PCM WAV format")
            frame_count = source.getnframes()
            frames = source.readframes(frame_count)
        assert reference_format is not None
        sample_rate = reference_format[2]
        expected_frames = round((clip.source_end - clip.source_start) * sample_rate)
        if abs(frame_count - expected_frames) > 1:
            raise ValueError(f"Manifest duration disagrees with WAV for {clip.call_id}")
        loaded.append((clip, frames, frame_count))

    assert reference_format is not None
    channels, sample_width, sample_rate, _ = reference_format
    bytes_per_frame = channels * sample_width
    total_frames = round((source_end - base) * sample_rate)
    canvas = bytearray(total_frames * bytes_per_frame)
    coverage = bytearray(total_frames)
    written: list[tuple[int, int, str]] = []
    overlap_frames = 0
    for clip, frames, frame_count in loaded:
        start_frame = round((clip.source_start - base) * sample_rate)
        end_frame = start_frame + frame_count
        if start_frame < 0 or end_frame > total_frames + 1:
            raise ValueError(f"Clip falls outside stitched span: {clip.call_id}")
        end_frame = min(end_frame, total_frames)
        frames = frames[: (end_frame - start_frame) * bytes_per_frame]
        for previous_start, previous_end, previous_id in written:
            overlap_start = max(start_frame, previous_start)
            overlap_end = min(end_frame, previous_end)
            if overlap_end <= overlap_start:
                continue
            current_offset = (overlap_start - start_frame) * bytes_per_frame
            canvas_offset = overlap_start * bytes_per_frame
            byte_count = (overlap_end - overlap_start) * bytes_per_frame
            if (
                frames[current_offset : current_offset + byte_count]
                != canvas[canvas_offset : canvas_offset + byte_count]
            ):
                raise ValueError(
                    f"PCM overlap mismatch between {previous_id} and {clip.call_id}"
                )
            overlap_frames += overlap_end - overlap_start
        byte_start = start_frame * bytes_per_frame
        byte_end = end_frame * bytes_per_frame
        canvas[byte_start:byte_end] = frames
        coverage[start_frame:end_frame] = b"\x01" * (end_frame - start_frame)
        written.append((start_frame, end_frame, clip.call_id))

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with wave.open(str(temporary), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(sample_width)
        output.setframerate(sample_rate)
        output.writeframes(canvas)
    temporary.replace(destination)
    gap_frames = coverage.count(0)
    return {
        "source_start": round(base, 6),
        "source_end": round(source_end, 6),
        "duration_sec": round(total_frames / sample_rate, 6),
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "gap_duration_sec": round(gap_frames / sample_rate, 6),
        "verified_overlap_duration_sec": round(overlap_frames / sample_rate, 6),
        "source_id": file_content_id(destination),
        "member_calls": [clip.call_id for clip in ordered],
    }
