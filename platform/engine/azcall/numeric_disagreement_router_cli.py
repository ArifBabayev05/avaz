from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .numeric_disagreement_router import route_numeric_disagreement
from .prediction_set_validation import read_source_verified_json


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Route source-verified transcripts on numeric disagreement"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--audio-judge", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    args = parser.parse_args()

    packet = args.packet.resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    requested = set(args.call)
    known = {str(call["call_id"]) for call in calls}
    unknown = sorted(requested - known)
    if unknown:
        parser.error(f"Unknown packet call(s): {', '.join(unknown)}")
    if requested:
        calls = [call for call in calls if str(call["call_id"]) in requested]

    baseline_root = args.baseline.resolve()
    judge_root = args.audio_judge.resolve()
    output_root = args.output_dir.resolve()
    rows = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call.get("source_id") or "")
        baseline = read_source_verified_json(
            baseline_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Numeric router baseline",
        )
        audio_judge = read_source_verified_json(
            judge_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Numeric router audio judge",
        )
        result, decision = route_numeric_disagreement(
            baseline=baseline,
            audio_judge=audio_judge,
        )
        _write(output_root / f"{call_id}.json", result)
        rows.append({"call_id": call_id, **decision})
        print(f"{call_id}: {decision['selected']}", flush=True)

    _write(
        output_root / "summary.json",
        {
            "schema_version": 1,
            "method": "numeric_disagreement_router_v1",
            "baseline": str(baseline_root),
            "audio_judge": str(judge_root),
            "call_count": len(rows),
            "audio_judge_selected_count": sum(
                row["selected"] == "audio_judge" for row in rows
            ),
            "calls": rows,
            "gold_used": False,
            "promotion_allowed": False,
        },
    )


if __name__ == "__main__":
    main()
