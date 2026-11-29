from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.hybrid_stt import (
    exclude_system_segments,
    fuse_results,
    map_provider_speaker_roles,
    merge_local_diarization,
)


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
        description="Attach provider timing and role evidence to prebuilt text results"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--text-dir", required=True)
    parser.add_argument("--timing-dir", required=True)
    parser.add_argument("--role-aware-dir", required=True)
    parser.add_argument("--local-dir")
    parser.add_argument("--exclude-system", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    text_root = Path(args.text_dir).resolve()
    timing_root = Path(args.timing_dir).resolve()
    role_root = Path(args.role_aware_dir).resolve()
    local_root = Path(args.local_dir).resolve() if args.local_dir else None
    output_root = Path(args.output_dir).resolve()
    tasks = _read(packet / "tasks.json")
    for call in tasks.get("calls", []):
        call_id = str(call["call_id"])
        result = fuse_results(
            text_result=_read(text_root / f"{call_id}.json"),
            role_result=_read(timing_root / f"{call_id}.json"),
            allow_unmapped_timing=True,
        )
        result = map_provider_speaker_roles(
            role_aware_result=_read(role_root / f"{call_id}.json"),
            provider_result=result,
            use_word_level_roles=True,
        )
        if local_root is not None:
            result = merge_local_diarization(
                result, _read(local_root / f"{call_id}.json")
            )
        if args.exclude_system:
            result = exclude_system_segments(result)
        result["selector"] = _read(text_root / f"{call_id}.json").get(
            "selector", {"gap_insertions": False}
        )
        _write(output_root / f"{call_id}.json", result)


if __name__ == "__main__":
    main()
