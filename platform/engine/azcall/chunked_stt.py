from __future__ import annotations

import math
import wave
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .audio import DecodedAudio
from .quality import AZ_WORD_PATTERN, normalize_word, normalized_words


CHUNKED_TEXT_STRATEGY_VERSION = "silence-aware-overlap-v1"


@dataclass(frozen=True, slots=True)
class AudioChunk:
    index: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def _mono_signal(samples: np.ndarray) -> np.ndarray:
    if samples.ndim != 2 or samples.shape[1] not in (1, 2):
        raise ValueError("Decoded samples must contain one or two channels")
    if samples.shape[1] == 1:
        return samples[:, 0].astype(np.float32, copy=False)
    return np.mean(samples.astype(np.float32), axis=1)


def _quiet_boundary(
    signal: np.ndarray,
    sample_rate: int,
    *,
    desired_sec: float,
    lower_sec: float,
    upper_sec: float,
) -> float:
    """Choose a nearby low-energy boundary without drifting far from target."""
    frame_sec = 0.04
    frame_samples = max(1, int(round(frame_sec * sample_rate)))
    lower = max(0, int(round(lower_sec * sample_rate)))
    upper = min(signal.size, int(round(upper_sec * sample_rate)))
    if upper - lower < frame_samples:
        return desired_sec

    candidates: list[tuple[float, float]] = []
    step = max(1, frame_samples // 2)
    for start in range(lower, upper - frame_samples + 1, step):
        frame = signal[start : start + frame_samples]
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-9))
        center_sec = (start + frame_samples / 2) / sample_rate
        distance_penalty = abs(center_sec - desired_sec) * 18.0
        candidates.append((rms + distance_penalty, center_sec))
    return min(candidates, key=lambda item: item[0])[1]


def plan_audio_chunks(
    decoded: DecodedAudio,
    *,
    target_sec: float = 24.0,
    overlap_sec: float = 2.5,
    boundary_search_sec: float = 1.5,
    min_tail_sec: float = 6.0,
) -> list[AudioChunk]:
    if target_sec <= 0:
        raise ValueError("target_sec must be positive")
    if overlap_sec < 0 or overlap_sec >= target_sec / 2:
        raise ValueError("overlap_sec must be non-negative and less than half a chunk")
    if boundary_search_sec < 0:
        raise ValueError("boundary_search_sec cannot be negative")

    duration = decoded.samples.shape[0] / decoded.sample_rate
    if duration <= target_sec + min_tail_sec:
        return [AudioChunk(index=0, start_sec=0.0, end_sec=round(duration, 3))]

    signal = _mono_signal(decoded.samples)
    chunks: list[AudioChunk] = []
    start = 0.0
    while start < duration:
        remaining = duration - start
        if remaining <= target_sec + min_tail_sec:
            end = duration
        else:
            desired = start + target_sec
            lower = max(start + target_sec * 0.72, desired - boundary_search_sec)
            upper = min(duration - min_tail_sec, desired + boundary_search_sec)
            end = _quiet_boundary(
                signal,
                decoded.sample_rate,
                desired_sec=desired,
                lower_sec=lower,
                upper_sec=upper,
            )
        end = min(duration, max(end, start + 0.1))
        chunks.append(
            AudioChunk(
                index=len(chunks),
                start_sec=round(start, 3),
                end_sec=round(end, 3),
            )
        )
        if math.isclose(end, duration, abs_tol=0.002):
            break
        next_start = max(0.0, end - overlap_sec)
        if next_start <= start:
            raise RuntimeError("Chunk planner did not advance")
        start = next_start
    return chunks


def write_audio_chunk(
    decoded: DecodedAudio,
    chunk: AudioChunk,
    destination: str | Path,
) -> Path:
    start = max(0, int(round(chunk.start_sec * decoded.sample_rate)))
    end = min(
        decoded.samples.shape[0], int(round(chunk.end_sec * decoded.sample_rate))
    )
    if end <= start:
        raise ValueError("Audio chunk is empty")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(decoded.channels)
        output.setsampwidth(2)
        output.setframerate(decoded.sample_rate)
        output.writeframes(
            decoded.samples[start:end].astype("<i2", copy=False).tobytes()
        )
    return target


def _tokens(text: str) -> list[dict]:
    return [
        {"text": match.group(0), "normalized": normalize_word(match.group(0))}
        for match in AZ_WORD_PATTERN.finditer(text)
    ]


def _boundary_overlap(left: list[dict], right: list[dict]) -> tuple[int, dict]:
    max_width = min(36, len(left), len(right))
    if max_width < 2:
        return 0, {"method": "none", "score": 0.0, "matched_tokens": 0}
    left_normalized = [token["normalized"] for token in left]
    right_normalized = [token["normalized"] for token in right]

    for width in range(max_width, 1, -1):
        if left_normalized[-width:] == right_normalized[:width]:
            return width, {
                "method": "exact_suffix_prefix",
                "score": 1.0,
                "matched_tokens": width,
            }

    best: tuple[float, int, int, int] | None = None
    minimum_width = min(4, max_width)
    for left_width in range(minimum_width, max_width + 1):
        left_part = left_normalized[-left_width:]
        for right_width in range(minimum_width, max_width + 1):
            right_part = right_normalized[:right_width]
            matcher = SequenceMatcher(None, left_part, right_part, autojunk=False)
            matching = max(matcher.get_matching_blocks(), key=lambda block: block.size)
            if matching.size < 2:
                continue
            if matching.a + matching.size < left_width - 2 or matching.b > 2:
                continue
            ratio = matcher.ratio()
            score = ratio - abs(left_width - right_width) * 0.012
            candidate = (score, matching.b + matching.size, matching.size, right_width)
            if best is None or candidate > best:
                best = candidate
    if best is None or best[0] < 0.68:
        return 0, {"method": "none", "score": 0.0, "matched_tokens": 0}
    score, drop_count, matched_count, _right_width = best
    return drop_count, {
        "method": "fuzzy_boundary_alignment",
        "score": round(score, 4),
        "matched_tokens": matched_count,
    }


def merge_chunk_texts(chunks: list[dict]) -> tuple[str, list[dict]]:
    if not chunks:
        raise ValueError("At least one chunk transcript is required")
    ordered = sorted(chunks, key=lambda item: (item["start_sec"], item["index"]))
    merged: list[dict] = []
    diagnostics: list[dict] = []
    for position, chunk in enumerate(ordered):
        incoming = _tokens(str(chunk.get("text", "")))
        if not incoming:
            diagnostics.append(
                {
                    "index": int(chunk["index"]),
                    "status": "empty",
                    "input_word_count": 0,
                    "dropped_prefix_word_count": 0,
                }
            )
            continue
        dropped = 0
        overlap = {"method": "first_chunk", "score": 1.0, "matched_tokens": 0}
        if merged:
            dropped, overlap = _boundary_overlap(merged, incoming)
        merged.extend(incoming[dropped:])
        diagnostics.append(
            {
                "index": int(chunk["index"]),
                "status": "merged",
                "input_word_count": len(incoming),
                "dropped_prefix_word_count": dropped,
                "boundary": overlap,
                "start_sec": float(chunk["start_sec"]),
                "end_sec": float(chunk["end_sec"]),
                "position": position,
            }
        )
    if not merged:
        raise ValueError("Chunk transcripts contain no words")
    return " ".join(token["text"] for token in merged), diagnostics


def build_chunked_text_result(
    *,
    source_id: str,
    model: str,
    duration_sec: float,
    chunks: list[dict],
) -> dict:
    text, diagnostics = merge_chunk_texts(chunks)
    ordered_chunks = sorted(
        chunks, key=lambda item: (item["start_sec"], item["index"])
    )
    total_cost = sum(float(chunk.get("cost") or 0.0) for chunk in chunks)
    total_elapsed = sum(float(chunk.get("elapsed_sec") or 0.0) for chunk in chunks)
    return {
        "schema_version": 1,
        "source_id": source_id,
        "provider": "openrouter_chunked_audio_context",
        "model": model,
        "model_family": f"{model}-chunked",
        "transcript": {
            "language": "aze",
            "text": text,
            "audio_duration_sec": duration_sec,
            "segments": [
                {
                    "start": float(chunk["start_sec"]),
                    "end": float(chunk["end_sec"]),
                    "text": str(chunk.get("text", "")).strip(),
                    "role": "unknown",
                    "overlap": False,
                    "words": [],
                    "timing_source": "audio_chunk_boundary",
                    "chunk_index": int(chunk["index"]),
                }
                for chunk in ordered_chunks
                if str(chunk.get("text", "")).strip()
            ],
        },
        "chunking": {
            "strategy": CHUNKED_TEXT_STRATEGY_VERSION,
            "chunk_count": len(chunks),
            "chunks": diagnostics,
        },
        "usage": {"cost": round(total_cost, 8)},
        "summary": {
            "status": "completed",
            "word_count": len(normalized_words(text)),
            "chunk_count": len(chunks),
            "provider_elapsed_sec": round(total_elapsed, 3),
            "cost": round(total_cost, 8),
            "accuracy_status": "awaiting_human_reference",
        },
    }
