from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.hybrid_stt import _segments_from_words


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _words(result: dict) -> list[dict]:
    return [
        copy.deepcopy(word)
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _nearest_role(words: list[dict], start: float, end: float) -> str:
    if not words:
        return "unknown"
    midpoint = (start + end) / 2
    ranked = sorted(
        words,
        key=lambda word: (
            abs(
                midpoint
                - (float(word.get("start", 0.0)) + float(word.get("end", 0.0)))
                / 2
            ),
            float(word.get("start", 0.0)),
        ),
    )
    role = str(ranked[0].get("role", "unknown"))
    return role if role in {"operator", "customer", "system"} else "unknown"


def _overlaps(intervals: list[list[float]], start: float, end: float) -> bool:
    return any(
        min(end, float(interval[1])) > max(start, float(interval[0]))
        for interval in intervals
        if len(interval) == 2
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace baseline words inside overlap crops with crop STT words"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--crop-packet", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--crop-prediction-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--use-native-roles", action="store_true")
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    crop_packet = Path(args.crop_packet).resolve()
    baseline_dir = Path(args.baseline_dir).resolve()
    crop_prediction_dir = Path(args.crop_prediction_dir).resolve()
    output = Path(args.output_dir).resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    crops_by_call: dict[str, list[dict]] = {}
    for crop in _read(crop_packet / "tasks.json").get("calls", []):
        original_call = str(crop["clip_provenance"]["original_call_id"])
        crops_by_call.setdefault(original_call, []).append(crop)

    rows: list[dict] = []
    for call in calls:
        call_id = str(call["call_id"])
        result = copy.deepcopy(_read(baseline_dir / f"{call_id}.json"))
        baseline_words = _words(result)
        selected_words = copy.deepcopy(baseline_words)
        replacements = 0
        inserted_words = 0
        overlap_intervals = result.get("diarization", {}).get(
            "overlap_intervals", []
        )
        for crop in sorted(
            crops_by_call.get(call_id, []),
            key=lambda row: float(row["clip_provenance"]["start_sec"]),
        ):
            start = float(crop["clip_provenance"]["start_sec"])
            end = float(crop["clip_provenance"]["end_sec"])
            crop_result = _read(
                crop_prediction_dir / f"{crop['call_id']}.json"
            )
            crop_words = _words(crop_result)
            if not crop_words:
                continue
            selected_words = [
                word
                for word in selected_words
                if not (
                    start
                    <= (
                        float(word.get("start", 0.0))
                        + float(word.get("end", word.get("start", 0.0)))
                    )
                    / 2
                    <= end
                )
            ]
            for word in crop_words:
                word["start"] = round(start + float(word.get("start", 0.0)), 3)
                word["end"] = round(start + float(word.get("end", 0.0)), 3)
                native_role = str(word.get("role", "unknown"))
                if not args.use_native_roles or native_role not in {
                    "operator",
                    "customer",
                    "system",
                }:
                    word["role"] = _nearest_role(
                        baseline_words,
                        float(word["start"]),
                        float(word["end"]),
                    )
                word["overlap"] = _overlaps(
                    overlap_intervals,
                    float(word["start"]),
                    float(word["end"]),
                )
                word["crop_source"] = str(crop_result.get("provider", "unknown"))
                word["crop_id"] = str(crop["call_id"])
                selected_words.append(word)
            replacements += 1
            inserted_words += len(crop_words)

        selected_words.sort(
            key=lambda word: (
                float(word.get("start", 0.0)),
                float(word.get("end", word.get("start", 0.0))),
                str(word.get("speaker", "unknown")),
            )
        )
        segments = _segments_from_words(selected_words)
        result["transcript"]["segments"] = segments
        result["transcript"]["text"] = " ".join(
            str(segment.get("text", "")).strip()
            for segment in segments
            if str(segment.get("text", "")).strip()
        )
        result["overlap_crop_route"] = {
            "strategy": "replace_padded_local_overlap_windows_v1",
            "crop_provider": (
                str(crop_result.get("provider", "unknown"))
                if replacements
                else None
            ),
            "replacement_count": replacements,
            "inserted_word_count": inserted_words,
            "use_native_roles": args.use_native_roles,
        }
        _write(output / f"{call_id}.json", result)
        rows.append(
            {
                "call_id": call_id,
                "replacement_count": replacements,
                "inserted_word_count": inserted_words,
            }
        )

    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "strategy": "replace_padded_local_overlap_windows_v1",
            "call_count": len(rows),
            "replaced_call_count": sum(row["replacement_count"] > 0 for row in rows),
            "replacement_count": sum(row["replacement_count"] for row in rows),
            "inserted_word_count": sum(row["inserted_word_count"] for row in rows),
            "calls": rows,
        },
    )


if __name__ == "__main__":
    main()
