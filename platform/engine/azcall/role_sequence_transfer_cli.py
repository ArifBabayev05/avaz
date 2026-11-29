from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .prediction_set_validation import read_source_verified_json
from .role_sequence_transfer import transfer_role_sequence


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
        description="Transfer source-verified business roles by lexical sequence"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--text-dir", type=Path, required=True)
    parser.add_argument("--role-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    output = args.output_dir.resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    rows = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call.get("source_id") or "")
        text_result = read_source_verified_json(
            args.text_dir.resolve() / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Role transfer text",
        )
        role_result = read_source_verified_json(
            args.role_dir.resolve() / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Role transfer roles",
        )
        result = transfer_role_sequence(
            text_result=text_result,
            role_result=role_result,
        )
        _write(output / f"{call_id}.json", result)
        rows.append({"call_id": call_id, **result["role_sequence_transfer"]})
        print(f"{call_id}: transferred", flush=True)
    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "method": "lexical_role_sequence_transfer_v1",
            "call_count": len(rows),
            "calls": rows,
            "gold_used": False,
            "promotion_allowed": False,
        },
    )


if __name__ == "__main__":
    main()
