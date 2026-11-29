#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a private full-call source packet for clipped Gold audio"
    )
    parser.add_argument("clip_packet", type=Path)
    parser.add_argument("audio_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clip_packet = args.clip_packet.resolve()
    audio_directory = args.audio_directory.resolve()
    output = args.output.resolve()
    manifest = json.loads((clip_packet / "tasks.json").read_text(encoding="utf-8"))
    required_sources = sorted(
        {
            str((call.get("clip_provenance") or {}).get("original_source_id", ""))
            for call in manifest.get("calls", [])
        }
        - {""}
    )
    by_source = {
        content_id(path): path.resolve()
        for path in sorted(audio_directory.iterdir())
        if path.is_file() and path.suffix.casefold() in {".wav", ".mp3", ".m4a", ".ogg"}
    }
    missing = sorted(set(required_sources) - set(by_source))
    if missing:
        parser.error(f"Original source audio is missing: {', '.join(missing)}")

    calls = [
        {
            "call_id": f"source_{index:02d}",
            "source_id": source_id,
            "audio_file": str(by_source[source_id]),
            "source_name": by_source[source_id].stem,
        }
        for index, source_id in enumerate(required_sources, start=1)
    ]
    payload = {
        "schema_version": 1,
        "private": True,
        "kind": "original_full_call_source_packet",
        "source_clip_packet": str(clip_packet),
        "call_count": len(calls),
        "calls": calls,
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "tasks.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    print(json.dumps({"output": str(output), "calls": len(calls)}))


if __name__ == "__main__":
    main()
