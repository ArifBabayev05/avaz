from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.openrouter_stt import load_env_value
from azcall.soniox_stt import run


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Soniox over a deterministic audio-variant manifest"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [
        row
        for row in manifest.get("variants", [])
        if str(row.get("variant")) == args.variant
    ]
    if not rows:
        parser.error(f"Variant is not present in manifest: {args.variant}")
    key = load_env_value("SONIOX_API_KEY", args.env_file)
    if not key:
        parser.error("SONIOX_API_KEY is not configured")

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        call_id = str(row["call_id"])
        destination = output / f"{call_id}.json"
        if destination.is_file():
            print(f"[{index}/{len(rows)}] cached {call_id}", flush=True)
            continue
        result = run(
            audio_path=root / str(row["audio_file"]),
            output_path=destination,
            api_key=key,
            language_hints=("az",),
            diarize=True,
            context=None,
            timeout_sec=args.timeout_sec,
        )
        result["source_id"] = str(row["source_id"])
        result["call_id"] = call_id
        result.setdefault("configuration", {})["audio_variant"] = args.variant
        _write_json(destination, result)
        print(
            f"[{index}/{len(rows)}] {call_id}: words={result['summary']['word_count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
