from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path


def _merge_intervals(
    intervals: list[tuple[float, float]], *, padding: float
) -> list[tuple[float, float]]:
    expanded = sorted(
        (max(0.0, start - padding), end + padding) for start, end in intervals
    )
    merged: list[tuple[float, float]] = []
    for start, end in expanded:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _in_intervals(start: float, end: float, intervals: list[tuple[float, float]]) -> bool:
    midpoint = (start + end) / 2
    return any(left <= midpoint <= right for left, right in intervals)


def _interval_index(
    start: float, end: float, intervals: list[tuple[float, float]]
) -> int | None:
    midpoint = (start + end) / 2
    return next(
        (index for index, (left, right) in enumerate(intervals) if left <= midpoint <= right),
        None,
    )


def _normalized_word(value: object) -> str:
    return re.sub(r"[^0-9a-zəğıöşüç]+", "", str(value).casefold())


def _words(prediction: dict) -> list[dict]:
    return [
        copy.deepcopy(word)
        for segment in prediction.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _prediction_overlap_intervals(prediction: dict) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for raw in prediction.get("diarization", {}).get("overlap_intervals", []):
        if isinstance(raw, dict):
            start, end = raw.get("start"), raw.get("end")
        else:
            try:
                start, end = raw
            except (TypeError, ValueError):
                continue
        try:
            parsed = (float(start), float(end))
        except (TypeError, ValueError):
            continue
        if parsed[1] > parsed[0]:
            intervals.append(parsed)
    return intervals


def _merged_turns(turns: list[dict], *, max_gap: float = 0.35) -> list[dict]:
    ordered = sorted(
        turns,
        key=lambda turn: (str(turn["speaker"]), float(turn["start"])),
    )
    merged: list[dict] = []
    for raw_turn in ordered:
        turn = copy.deepcopy(raw_turn)
        if (
            merged
            and merged[-1]["speaker"] == turn["speaker"]
            and float(turn["start"]) <= float(merged[-1]["end"]) + max_gap
        ):
            merged[-1]["end"] = max(
                float(merged[-1]["end"]), float(turn["end"])
            )
        else:
            merged.append(turn)
    return sorted(merged, key=lambda turn: (float(turn["start"]), str(turn["speaker"])))


def _clip_turns_to_intervals(
    turns: list[dict], intervals: list[tuple[float, float]]
) -> list[dict]:
    clipped: list[dict] = []
    for turn in turns:
        for left, right in intervals:
            start = max(float(turn["start"]), left)
            end = min(float(turn["end"]), right)
            if end > start:
                clipped.append(
                    {
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "speaker": turn["speaker"],
                    }
                )
    return clipped


def _oracle_base_role_map(base: dict, gold: dict) -> dict[str, str]:
    speakers = {
        str(word.get("speaker"))
        for word in _words(base)
        if word.get("speaker") is not None
    }
    result: dict[str, str] = {}
    for speaker in speakers:
        scores = {"operator": 0.0, "customer": 0.0}
        for word in _words(base):
            if str(word.get("speaker")) != speaker:
                continue
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            for segment in gold["segments"]:
                role = str(segment["role"])
                scores[role] += max(
                    0.0,
                    min(end, float(segment["end"]))
                    - max(start, float(segment["start"])),
                )
        result[speaker] = max(scores, key=scores.get)
    return result


def fuse(
    *,
    base_path: Path,
    separated_path: Path,
    gold_path: Path | None,
    output: Path,
    padding: float,
    oracle_base_roles: bool,
    overlap_source_path: Path | None,
    preserve_separated_speaker: bool,
    strategy: str,
) -> dict:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    separated = json.loads(separated_path.read_text(encoding="utf-8"))
    gold = (
        json.loads(gold_path.read_text(encoding="utf-8"))
        if gold_path is not None
        else None
    )
    stitch = separated.get("embedding_stitch")
    if isinstance(stitch, dict) and stitch.get("eligible") is False:
        result = copy.deepcopy(base)
        result["partial_separation_fusion"] = {
            "applied": False,
            "reason": stitch.get("reason", "embedding_stitch_ineligible"),
            "oracle_overlap_boundaries": False,
            "oracle_source_role_assignment": False,
            "oracle_base_role_assignment": False,
            "production_eligible": False,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
    if overlap_source_path is None:
        if gold is None:
            raise ValueError("--gold is required when --overlap-source is omitted")
        raw_overlap_intervals = [
            (float(segment["start"]), float(segment["end"]))
            for segment in gold["segments"]
            if segment.get("overlap") is True
        ]
    else:
        overlap_source = json.loads(overlap_source_path.read_text(encoding="utf-8"))
        raw_overlap_intervals = _prediction_overlap_intervals(overlap_source)
    overlap_intervals = _merge_intervals(raw_overlap_intervals, padding=padding)
    if oracle_base_roles and gold is None:
        raise ValueError("--gold is required with --oracle-base-roles")
    base_role_map = (
        _oracle_base_role_map(base, gold)
        if oracle_base_roles and gold is not None
        else {}
    )

    selected: list[tuple[str, dict]] = []
    base_words = _words(base)
    separated_words = _words(separated)
    if strategy == "replace":
        for word in base_words:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            if end > start and not _in_intervals(start, end, overlap_intervals):
                selected.append(("base", word))
        for word in separated_words:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            if end > start and _in_intervals(start, end, overlap_intervals):
                selected.append(("separated", word))
    elif strategy == "add_secondary":
        # This strategy is additive: every base word must survive byte-for-byte
        # semantically, including occasional zero-duration ASR tokens. Dropping
        # one would create a regression even when no separated word is accepted.
        selected.extend(("base", word) for word in base_words)
        interval_base_words: dict[int, list[dict]] = {
            index: [] for index in range(len(overlap_intervals))
        }
        for word in base_words:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            index = _interval_index(start, end, overlap_intervals)
            if index is not None:
                interval_base_words[index].append(word)
        for word in separated_words:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            index = _interval_index(start, end, overlap_intervals)
            if index is None:
                continue
            nearby = interval_base_words[index]
            speakers = Counter(
                str(item.get("speaker"))
                for item in nearby
                if item.get("speaker") is not None
            )
            if not speakers:
                continue
            dominant = speakers.most_common(1)[0][0]
            if str(word.get("speaker")) == f"base_{dominant}":
                continue
            base_tokens = {
                _normalized_word(item.get("text")) for item in nearby
            }
            if _normalized_word(word.get("text")) in base_tokens:
                continue
            selected.append(("separated", word))
    else:
        raise ValueError(f"Unsupported fusion strategy: {strategy}")
    selected.sort(
        key=lambda item: (
            float(item[1].get("start", 0.0)),
            0 if item[0] == "base" else 1,
            str(item[1].get("speaker", "")),
        )
    )

    segments: list[dict] = []
    separated_turns: list[dict] = []
    for source, raw_word in selected:
        word = copy.deepcopy(raw_word)
        start = round(float(word["start"]), 3)
        end = round(float(word["end"]), 3)
        speaker = str(word.get("speaker", "unknown"))
        role = str(word.get("role", "unknown"))
        if source == "base":
            role = base_role_map.get(
                str(raw_word.get("speaker")),
                f"speaker_{raw_word.get('speaker', 'unknown')}",
            )
            speaker = (
                f"base_{role}"
                if oracle_base_roles
                else f"base_{speaker}"
            )
            word["overlap"] = False
        else:
            if not preserve_separated_speaker:
                speaker = f"separated_{speaker}"
            word["overlap"] = True
        word["speaker"] = speaker
        word["role"] = role
        word["start"] = start
        word["end"] = end
        segments.append(
            {
                "start": start,
                "end": end,
                "text": str(word.get("text", "")).strip(),
                "speaker": speaker,
                "role": role,
                "words": [word],
                "fusion_source": source,
            }
        )
        if source == "separated":
            separated_turns.append(
                {"start": start, "end": end, "speaker": speaker}
            )

    base_turns = []
    for raw_turn in base.get("diarization", {}).get("turns", []):
        turn = copy.deepcopy(raw_turn)
        raw_speaker = str(turn.get("speaker", "unknown"))
        turn["speaker"] = (
            f"base_{base_role_map.get(raw_speaker, 'unknown')}"
            if oracle_base_roles
            else f"base_{raw_speaker}"
        )
        base_turns.append(turn)
    turns = base_turns + _merged_turns(
        _clip_turns_to_intervals(separated_turns, overlap_intervals)
    )

    result = copy.deepcopy(base)
    result["transcript"] = {"segments": segments}
    result["diarization"] = {
        "turns": turns,
        "overlap_intervals": [
            {"start": round(start, 3), "end": round(end, 3)}
            for start, end in overlap_intervals
        ],
    }
    result["partial_separation_fusion"] = {
        "applied": True,
        "oracle_overlap_boundaries": overlap_source_path is None,
        "oracle_source_role_assignment": bool(
            stitch.get("oracle_role_assignment")
        )
        if isinstance(stitch, dict)
        else False,
        "oracle_base_role_assignment": oracle_base_roles,
        "production_eligible": False,
        "padding_sec": padding,
        "strategy": strategy,
        "base_word_count": sum(source == "base" for source, _ in selected),
        "separated_word_count": sum(
            source == "separated" for source, _ in selected
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--separated", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--padding", type=float, default=0.0)
    parser.add_argument("--oracle-base-roles", action="store_true")
    parser.add_argument("--overlap-source", type=Path)
    parser.add_argument("--preserve-separated-speaker", action="store_true")
    parser.add_argument(
        "--strategy", choices=("replace", "add_secondary"), default="replace"
    )
    args = parser.parse_args()
    result = fuse(
        base_path=args.base,
        separated_path=args.separated,
        gold_path=args.gold,
        output=args.output,
        padding=args.padding,
        oracle_base_roles=args.oracle_base_roles,
        overlap_source_path=args.overlap_source,
        preserve_separated_speaker=args.preserve_separated_speaker,
        strategy=args.strategy,
    )
    print(json.dumps(result["partial_separation_fusion"], ensure_ascii=False))


if __name__ == "__main__":
    main()
