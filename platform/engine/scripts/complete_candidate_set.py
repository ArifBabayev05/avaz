from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Complete a sparse research candidate set with a full fallback set "
            "without mixing transcripts or consulting Gold."
        )
    )
    parser.add_argument("--primary-dir", required=True)
    parser.add_argument("--fallback-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    primary_root = Path(args.primary_dir).resolve()
    fallback_root = Path(args.fallback_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    if output_root in {primary_root, fallback_root}:
        parser.error("--output-dir must differ from both input directories")

    primary_paths = {path.name: path for path in primary_root.glob("call_*.json")}
    fallback_paths = {path.name: path for path in fallback_root.glob("call_*.json")}
    if not fallback_paths:
        raise ValueError("Fallback candidate set contains no call JSON files")
    unexpected = sorted(set(primary_paths) - set(fallback_paths))
    if unexpected:
        raise ValueError(f"Primary calls missing from fallback set: {unexpected}")

    primary_calls: list[str] = []
    fallback_calls: list[str] = []
    for filename, fallback_path in sorted(fallback_paths.items()):
        selected_path = primary_paths.get(filename, fallback_path)
        selected_from = "primary" if filename in primary_paths else "fallback"
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        fallback = json.loads(fallback_path.read_text(encoding="utf-8"))
        selected_source_id = str(selected.get("source_id") or "")
        fallback_source_id = str(fallback.get("source_id") or "")
        if not selected_source_id or selected_source_id != fallback_source_id:
            raise ValueError(f"source_id mismatch for {filename}")
        selected["candidate_completion"] = {
            "selected_from": selected_from,
            "primary_directory": str(primary_root),
            "fallback_directory": str(fallback_root),
            "gold_used": False,
        }
        _write_json_atomic(output_root / filename, selected)
        call_id = filename.removesuffix(".json")
        if selected_from == "primary":
            primary_calls.append(call_id)
        else:
            fallback_calls.append(call_id)

    summary = {
        "schema_version": 1,
        "report_type": "gold_free_candidate_completion",
        "primary_directory": str(primary_root),
        "fallback_directory": str(fallback_root),
        "output_directory": str(output_root),
        "call_count": len(fallback_paths),
        "primary_call_count": len(primary_calls),
        "fallback_call_count": len(fallback_calls),
        "primary_calls": primary_calls,
        "fallback_calls": fallback_calls,
        "gold_used": False,
    }
    _write_json_atomic(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
