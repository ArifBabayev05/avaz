from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .evaluation import normalize_role
from .quality import normalized_words


@dataclass(frozen=True, slots=True)
class TimedToken:
    text: str
    start: float
    end: float
    role: str


def _tokens(prediction: dict) -> list[TimedToken]:
    operator_name = prediction.get("operator_name")
    words = [
        word
        for segment in prediction.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    words.sort(key=lambda word: (word.get("start", 0.0), word.get("end", 0.0)))
    result: list[TimedToken] = []
    for word in words:
        start = float(word.get("start", 0.0))
        end = max(start, float(word.get("end", start)))
        role = normalize_role(word.get("role"), operator_name)
        for token in normalized_words(str(word.get("text", ""))):
            result.append(TimedToken(token, start, end, role))
    return result


def _interval(tokens: list[TimedToken]) -> tuple[float, float] | None:
    if not tokens:
        return None
    return min(token.start for token in tokens), max(token.end for token in tokens)


def _numeric(tokens: list[TimedToken]) -> bool:
    return any(re.fullmatch(r"\d+(?:[.,]\d+)?", token.text) for token in tokens)


def _pair_regions(
    left_name: str,
    left: list[TimedToken],
    right_name: str,
    right: list[TimedToken],
) -> list[dict]:
    matcher = SequenceMatcher(
        None,
        [token.text for token in left],
        [token.text for token in right],
        autojunk=False,
    )
    regions: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left_slice = left[i1:i2]
        right_slice = right[j1:j2]
        if tag == "equal":
            for left_token, right_token in zip(left_slice, right_slice, strict=True):
                if left_token.role == right_token.role:
                    continue
                start = min(left_token.start, right_token.start)
                end = max(left_token.end, right_token.end)
                regions.append(
                    {
                        "start": start,
                        "end": end,
                        "pairs": {f"{left_name}:{right_name}"},
                        "disagreement_tokens": 1,
                        "numeric_disagreement": _numeric([left_token, right_token]),
                        "role_disagreement": True,
                    }
                )
            continue

        combined = left_slice + right_slice
        bounds = _interval(combined)
        if bounds is None:
            anchors = []
            if i1 and left:
                anchors.append(left[i1 - 1])
            if i1 < len(left):
                anchors.append(left[i1])
            if j1 and right:
                anchors.append(right[j1 - 1])
            if j1 < len(right):
                anchors.append(right[j1])
            bounds = _interval(anchors)
        if bounds is None:
            continue
        regions.append(
            {
                "start": bounds[0],
                "end": bounds[1],
                "pairs": {f"{left_name}:{right_name}"},
                "disagreement_tokens": max(len(left_slice), len(right_slice)),
                "numeric_disagreement": _numeric(combined),
                "role_disagreement": any(
                    token.role != "unknown" for token in combined
                )
                and {token.role for token in combined if token.role != "unknown"}
                not in ({"operator"}, {"customer"}, {"system"}),
            }
        )
    return regions


def _candidate_text(prediction: dict, start: float, end: float) -> str:
    selected = []
    for segment in prediction.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            word_start = float(word.get("start", 0.0))
            word_end = float(word.get("end", word_start))
            if min(end, word_end) > max(start, word_start):
                selected.append(str(word.get("text", "")).strip())
    return " ".join(part for part in selected if part)


def disagreement_regions(
    predictions: dict[str, dict],
    *,
    audio_duration_sec: float,
    include_text: bool = False,
    padding_sec: float = 0.35,
    merge_gap_sec: float = 0.8,
    max_region_sec: float = 20.0,
    max_regions: int = 24,
) -> list[dict]:
    """Return bounded cross-model disagreement spans for targeted review.

    Transcript candidates are excluded by default so aggregate exports remain
    PII-free. ``include_text=True`` is intended only for tenant-private review.
    """
    if len(predictions) < 2:
        raise ValueError("At least two predictions are required")
    source_ids = {str(item.get("source_id", "")) for item in predictions.values()}
    if "" in source_ids or len(source_ids) != 1:
        raise ValueError("All predictions must have the same non-empty source_id")
    if audio_duration_sec <= 0:
        raise ValueError("audio_duration_sec must be positive")

    names = list(predictions)
    token_map = {name: _tokens(prediction) for name, prediction in predictions.items()}
    reference = names[0]
    raw: list[dict] = []
    for other in names[1:]:
        raw.extend(
            _pair_regions(reference, token_map[reference], other, token_map[other])
        )
    if not raw:
        return []

    merged: list[dict] = []
    for region in sorted(raw, key=lambda item: (item["start"], item["end"])):
        start = max(0.0, float(region["start"]) - padding_sec)
        end = min(audio_duration_sec, float(region["end"]) + padding_sec)
        if end <= start:
            continue
        if merged and start <= merged[-1]["end"] + merge_gap_sec:
            current = merged[-1]
            current["end"] = max(current["end"], end)
            current["pairs"].update(region["pairs"])
            current["disagreement_tokens"] += region["disagreement_tokens"]
            current["numeric_disagreement"] |= region["numeric_disagreement"]
            current["role_disagreement"] |= region["role_disagreement"]
        else:
            merged.append(
                {
                    "start": start,
                    "end": end,
                    "pairs": set(region["pairs"]),
                    "disagreement_tokens": int(region["disagreement_tokens"]),
                    "numeric_disagreement": bool(region["numeric_disagreement"]),
                    "role_disagreement": bool(region["role_disagreement"]),
                }
            )

    bounded: list[dict] = []
    for region in merged:
        cursor = region["start"]
        while cursor < region["end"]:
            stop = min(region["end"], cursor + max_region_sec)
            piece = dict(region)
            piece["start"] = cursor
            piece["end"] = stop
            bounded.append(piece)
            cursor = stop

    for region in bounded:
        duration = region["end"] - region["start"]
        region["priority_score"] = round(
            len(region["pairs"])
            + min(3.0, region["disagreement_tokens"] / max(duration, 0.25))
            + (4.0 if region["numeric_disagreement"] else 0.0)
            + (2.0 if region["role_disagreement"] else 0.0),
            4,
        )
    selected = sorted(
        bounded,
        key=lambda item: (-item["priority_score"], item["start"]),
    )[:max_regions]
    selected.sort(key=lambda item: item["start"])

    result: list[dict] = []
    for region in selected:
        start = round(region["start"], 3)
        end = round(region["end"], 3)
        item = {
            "start": start,
            "end": end,
            "duration_sec": round(end - start, 3),
            "model_pairs": sorted(region["pairs"]),
            "disagreement_tokens": region["disagreement_tokens"],
            "numeric_disagreement": region["numeric_disagreement"],
            "role_disagreement": region["role_disagreement"],
            "priority_score": region["priority_score"],
        }
        if include_text:
            item["candidates"] = {
                name: _candidate_text(prediction, start, end)
                for name, prediction in predictions.items()
            }
        result.append(item)
    return result
