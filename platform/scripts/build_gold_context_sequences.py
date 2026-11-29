#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.context_stitch import ContextClip, contiguous_runs, stitch_pcm_wav  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct contiguous private Gold clips for full-context ASR tests"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gap-sec", type=float, default=1.25)
    args = parser.parse_args()
    packet = args.packet.resolve()
    output = args.output.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls_by_group: dict[str, list[dict]] = {}
    for call in manifest.get("calls", []):
        provenance = call.get("clip_provenance") or {}
        group = str(provenance.get("original_source_id", ""))
        if not group or provenance.get("source_start") is None or provenance.get("source_end") is None:
            continue
        calls_by_group.setdefault(group, []).append(call)

    sequence_calls: list[dict] = []
    sequence_index = 0
    for group, calls in sorted(calls_by_group.items()):
        by_id = {str(call["call_id"]): call for call in calls}
        clips = [
            ContextClip(
                call_id=str(call["call_id"]),
                audio_path=packet / str(call["audio_file"]),
                source_start=float(call["clip_provenance"]["source_start"]),
                source_end=float(call["clip_provenance"]["source_end"]),
            )
            for call in calls
        ]
        for run in contiguous_runs(clips, max_gap_sec=args.max_gap_sec):
            sequence_index += 1
            call_id = f"context_{sequence_index:02d}"
            relative_audio = Path("audio") / f"{call_id}.wav"
            stitched = stitch_pcm_wav(run, output / relative_audio)
            members = []
            for clip in run:
                original = by_id[clip.call_id]
                members.append(
                    {
                        "call_id": clip.call_id,
                        "source_id": str(original["source_id"]),
                        "source_start": clip.source_start,
                        "source_end": clip.source_end,
                        "relative_start": round(
                            clip.source_start - float(stitched["source_start"]), 6
                        ),
                        "relative_end": round(
                            clip.source_end - float(stitched["source_start"]), 6
                        ),
                    }
                )
            sequence_calls.append(
                {
                    "call_id": call_id,
                    "source_id": stitched["source_id"],
                    "audio_file": str(relative_audio),
                    "audio_duration_sec": stitched["duration_sec"],
                    "context_provenance": {
                        "original_source_id": group,
                        **stitched,
                        "members": members,
                    },
                }
            )

    if not sequence_calls:
        parser.error("No contiguous multi-clip sequences were found")
    result = {
        "schema_version": 1,
        "private": True,
        "kind": "reconstructed_gold_full_context_sequences",
        "max_gap_sec": args.max_gap_sec,
        "call_count": len(sequence_calls),
        "member_call_count": sum(
            len(call["context_provenance"]["members"]) for call in sequence_calls
        ),
        "calls": sequence_calls,
    }
    target = output / "tasks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    print(
        json.dumps(
            {
                "output": str(output),
                "sequences": result["call_count"],
                "member_calls": result["member_call_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
