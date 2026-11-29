from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.hybrid_stt import fuse_role_aware_results, merge_local_diarization


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align role-aware packet transcripts to provider timestamps"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--role-aware-dir", required=True)
    parser.add_argument("--timing-dir", required=True)
    parser.add_argument("--local-dir")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    role_root = Path(args.role_aware_dir).resolve()
    timing_root = Path(args.timing_dir).resolve()
    local_root = Path(args.local_dir).resolve() if args.local_dir else None
    output_root = Path(args.output_dir).resolve()
    manifest = _read_json(packet / "tasks.json")
    rows: list[dict] = []
    for index, call in enumerate(manifest.get("calls", []), start=1):
        call_id = str(call["call_id"])
        role_aware = _read_json(role_root / f"{call_id}.json")
        timing = _read_json(timing_root / f"{call_id}.json")
        result = fuse_role_aware_results(
            role_aware_result=role_aware,
            timing_result=timing,
        )
        if local_root is not None:
            result = merge_local_diarization(
                result, _read_json(local_root / f"{call_id}.json")
            )
        result["call_id"] = call_id
        result["status"] = "completed"
        _write_json(output_root / f"{call_id}.json", result)
        row = {
            "call_id": call_id,
            "word_count": int(result.get("summary", {}).get("word_count", 0)),
            "role_word_counts": result.get("summary", {}).get(
                "role_word_counts", {}
            ),
            "overlap_word_count": sum(
                bool(word.get("overlap"))
                for segment in result.get("transcript", {}).get("segments", [])
                for word in segment.get("words", [])
            ),
            "exact_token_ratio": result.get("alignment", {}).get(
                "exact_token_ratio", 0.0
            ),
        }
        rows.append(row)
        print(
            f"[{index}/{len(manifest['calls'])}] {call_id}: "
            f"words={row['word_count']} overlap={row['overlap_word_count']}",
            flush=True,
        )

    _write_json(
        output_root / "summary.json",
        {"schema_version": 1, "call_count": len(rows), "calls": rows},
    )


if __name__ == "__main__":
    main()
