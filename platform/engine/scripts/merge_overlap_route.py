from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.hybrid_stt import _segments_from_words


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _words(result: dict) -> list[dict]:
    return [
        word
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep ROVER outside overlap and the prior production route inside overlap"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--rover-dir", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    packet = Path(args.packet).resolve()
    rover_root = Path(args.rover_dir).resolve()
    base_root = Path(args.base_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    calls = _read(packet / "tasks.json").get("calls", [])
    for call in calls:
        call_id = str(call["call_id"])
        rover = _read(rover_root / f"{call_id}.json")
        base = _read(base_root / f"{call_id}.json")
        rover_words = _words(rover)
        base_overlap = [word for word in _words(base) if bool(word.get("overlap"))]
        if base_overlap:
            selected = [word for word in rover_words if not bool(word.get("overlap"))]
            selected.extend(copy.deepcopy(base_overlap))
            selected.sort(
                key=lambda word: (
                    float(word.get("start", 0.0)),
                    float(word.get("end", word.get("start", 0.0))),
                    str(word.get("speaker", "unknown")),
                )
            )
            result = copy.deepcopy(rover)
            result["transcript"]["segments"] = _segments_from_words(selected)
            result["transcript"]["text"] = " ".join(
                str(segment.get("text", "")).strip()
                for segment in result["transcript"]["segments"]
                if str(segment.get("text", "")).strip()
            )
            result["overlap_text_route"] = {
                "strategy": "prior_production_words_inside_local_overlap_v1",
                "rover_overlap_words_replaced": sum(
                    bool(word.get("overlap")) for word in rover_words
                ),
                "base_overlap_words_inserted": len(base_overlap),
            }
        else:
            result = rover
            result["overlap_text_route"] = {
                "strategy": "rover_no_overlap_words_to_replace",
                "rover_overlap_words_replaced": 0,
                "base_overlap_words_inserted": 0,
            }
        (output / f"{call_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
