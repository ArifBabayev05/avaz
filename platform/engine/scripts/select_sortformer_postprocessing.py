from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.sortformer_diarization import select_postprocessed_turns


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the production primary/conservative Sortformer guard"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--primary-dir", type=Path, required=True)
    parser.add_argument("--conservative-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = _read(args.packet.resolve() / "tasks.json")
    primary_root = args.primary_dir.resolve()
    conservative_root = args.conservative_dir.resolve()
    output_root = args.output_dir.resolve()
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        primary = _read(primary_root / f"{call_id}.json")
        conservative = _read(conservative_root / f"{call_id}.json")
        turns, selection = select_postprocessed_turns(
            list(primary.get("diarization", {}).get("turns", [])),
            list(conservative.get("diarization", {}).get("turns", [])),
        )
        result = copy.deepcopy(primary if selection["selected"] == "primary" else conservative)
        result["diarization"]["turns"] = turns
        result["postprocessing_selection"] = {
            **selection,
            "primary_thresholds": {"onset": 0.45, "offset": 0.45},
            "conservative_thresholds": {"onset": 0.55, "offset": 0.45},
        }
        _write(output_root / f"{call_id}.json", result)
        print(f"{call_id}: {selection['selected']}", flush=True)


if __name__ == "__main__":
    main()
