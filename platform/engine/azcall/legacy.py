from __future__ import annotations

import json
from pathlib import Path

from .models import TranscriptPass, TranscriptSegment, Word


def load_legacy_transcript(
    path: str | Path,
    speech_duration_sec: float,
    name: str = "primary",
) -> TranscriptPass:
    """Load the exploratory JSON format into the production domain model."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments: list[TranscriptSegment] = []
    for raw_segment in data.get("segments", []):
        words = [
            Word(
                start=float(raw_word.get("start", raw_segment.get("start", 0.0))),
                end=float(raw_word.get("end", raw_segment.get("end", 0.0))),
                text=str(raw_word.get("word", raw_word.get("text", ""))),
                probability=float(raw_word.get("probability", 0.0)),
            )
            for raw_word in raw_segment.get("words", [])
        ]
        segments.append(
            TranscriptSegment(
                start=float(raw_segment.get("start", 0.0)),
                end=float(raw_segment.get("end", 0.0)),
                text=str(raw_segment.get("text", "")),
                avg_logprob=(
                    float(raw_segment["avg_logprob"])
                    if raw_segment.get("avg_logprob") is not None
                    else None
                ),
                no_speech_prob=(
                    float(raw_segment["no_speech_prob"])
                    if raw_segment.get("no_speech_prob") is not None
                    else None
                ),
                words=words,
            )
        )

    audio_duration = float(
        data.get(
            "duration_sec",
            max((segment.end for segment in segments), default=speech_duration_sec),
        )
    )
    return TranscriptPass(
        name=name,
        model=str(data.get("model", "legacy")),
        language=str(data.get("language", "az")),
        language_probability=float(data.get("language_probability", 1.0)),
        audio_duration_sec=audio_duration,
        speech_duration_sec=speech_duration_sec,
        elapsed_sec=float(data.get("elapsed_sec", 0.0)),
        segments=segments,
    )
