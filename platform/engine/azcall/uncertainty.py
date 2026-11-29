from __future__ import annotations

from .models import Word


def confidence_regions(
    words: list[Word],
    *,
    probability_threshold: float = 0.55,
    context_sec: float = 0.65,
    merge_gap_sec: float = 0.9,
    max_region_sec: float = 12.0,
    max_total_sec: float = 36.0,
    max_regions: int = 6,
    audio_duration_sec: float | None = None,
) -> list[dict[str, float | int]]:
    """Locate bounded transcript intervals that deserve a second acoustic look.

    No word text is returned, so these metrics are safe to retain in ordinary
    quality/audit responses. The time budget prevents a warning-only repair
    path from becoming an accidental full-call re-decode.
    """
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    low_words = [
        word for word in ordered if word.probability < probability_threshold
    ]
    if not low_words:
        return []

    raw: list[dict[str, float | int]] = []
    for word in low_words:
        start = max(0.0, word.start - context_sec)
        end = max(start + 0.05, word.end + context_sec)
        if audio_duration_sec is not None:
            end = min(end, audio_duration_sec)
        deficit = max(0.0, probability_threshold - word.probability)
        if (
            raw
            and start <= float(raw[-1]["end"]) + merge_gap_sec
            and max(end, float(raw[-1]["end"])) - float(raw[-1]["start"])
            <= max_region_sec
        ):
            raw[-1]["end"] = max(end, float(raw[-1]["end"]))
            raw[-1]["low_confidence_words"] = (
                int(raw[-1]["low_confidence_words"]) + 1
            )
            raw[-1]["confidence_deficit"] = (
                float(raw[-1]["confidence_deficit"]) + deficit
            )
        else:
            if raw and start < float(raw[-1]["end"]):
                start = float(raw[-1]["end"])
            if end <= start:
                raw[-1]["low_confidence_words"] = (
                    int(raw[-1]["low_confidence_words"]) + 1
                )
                raw[-1]["confidence_deficit"] = (
                    float(raw[-1]["confidence_deficit"]) + deficit
                )
                continue
            raw.append(
                {
                    "start": start,
                    "end": min(end, start + max_region_sec),
                    "low_confidence_words": 1,
                    "confidence_deficit": deficit,
                }
            )

    scored: list[dict[str, float | int]] = []
    for region in raw:
        start = float(region["start"])
        end = float(region["end"])
        region_words = [
            word for word in ordered if word.end > start and word.start < end
        ]
        probabilities = [word.probability for word in region_words]
        mean_probability = (
            sum(probabilities) / len(probabilities) if probabilities else 0.0
        )
        low_count = int(region["low_confidence_words"])
        overlap_words = sum(word.overlap for word in region_words)
        priority = (
            float(region["confidence_deficit"])
            + low_count * 0.08
            + overlap_words * 0.03
        )
        scored.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration_sec": round(end - start, 3),
                "low_confidence_words": low_count,
                "total_words": len(region_words),
                "mean_probability": round(mean_probability, 4),
                "overlap_words": overlap_words,
                "priority_score": round(priority, 4),
            }
        )

    selected: list[dict[str, float | int]] = []
    used_seconds = 0.0
    for region in sorted(
        scored,
        key=lambda item: (
            float(item["priority_score"]),
            int(item["low_confidence_words"]),
        ),
        reverse=True,
    ):
        duration = float(region["duration_sec"])
        if len(selected) >= max_regions or used_seconds + duration > max_total_sec:
            continue
        selected.append(region)
        used_seconds += duration
    return sorted(selected, key=lambda item: float(item["start"]))
