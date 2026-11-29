from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.hybrid_stt import fuse_results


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
        description="Attach an experimental timing/speaker result to fixed text"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--text-dir", type=Path, required=True)
    parser.add_argument("--timing-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    args = parser.parse_args()

    packet = args.packet.resolve()
    text_root = args.text_dir.resolve()
    timing_root = args.timing_dir.resolve()
    output_root = args.output_dir.resolve()
    manifest = _read(packet / "tasks.json")
    calls = manifest.get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    for call in calls:
        call_id = str(call["call_id"])
        fixed_text = _read(text_root / f"{call_id}.json")
        timing = _read(timing_root / f"{call_id}.json")
        result = fuse_results(
            text_result=fixed_text,
            role_result=timing,
            allow_unmapped_timing=True,
        )
        result["experiment"] = {
            "strategy": "fixed_text_experimental_timing_fusion",
            "text_source": str(fixed_text.get("model")),
            "timing_source": str(timing.get("model")),
            "promotion_allowed": False,
        }
        _write(output_root / f"{call_id}.json", result)
        print(f"{call_id}: fused", flush=True)


if __name__ == "__main__":
    main()
