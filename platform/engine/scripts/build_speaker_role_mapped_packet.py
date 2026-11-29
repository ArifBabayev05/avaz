from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.hybrid_stt import map_provider_speaker_roles, merge_local_diarization


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map provider speaker IDs from role-aware transcript context"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--role-aware-dir", required=True)
    parser.add_argument("--provider-dir", required=True)
    parser.add_argument("--local-dir")
    parser.add_argument("--word-level-roles", action="store_true")
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    role_root = Path(args.role_aware_dir).resolve()
    provider_root = Path(args.provider_dir).resolve()
    local_root = Path(args.local_dir).resolve() if args.local_dir else None
    output_root = Path(args.output_dir).resolve()
    calls = _read_json(packet / "tasks.json").get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    rows: list[dict] = []
    for index, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        result = map_provider_speaker_roles(
            role_aware_result=_read_json(role_root / f"{call_id}.json"),
            provider_result=_read_json(provider_root / f"{call_id}.json"),
            use_word_level_roles=args.word_level_roles,
        )
        if local_root is not None:
            result = merge_local_diarization(
                result, _read_json(local_root / f"{call_id}.json")
            )
        result["call_id"] = call_id
        output = output_root / f"{call_id}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        row = {
            "call_id": call_id,
            "speaker_mapping": result["speaker_role_transfer"]["speaker_mapping"],
            "accepted_alignment_pairs": result["speaker_role_transfer"][
                "accepted_alignment_pairs"
            ],
        }
        rows.append(row)
        print(
            f"[{index}/{len(calls)}] {call_id}: mapping={row['speaker_mapping']}",
            flush=True,
        )
    (output_root / "summary.json").write_text(
        json.dumps({"schema_version": 1, "calls": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
