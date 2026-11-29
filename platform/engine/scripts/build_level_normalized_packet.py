from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.production_ensemble import write_level_normalized_wav
from scripts.build_preprocessed_packet import build_preprocessed_packet


TRANSFORM = "dc-remove-p995-peak-normalize-0.72-v1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the validated robust level-normalized audio packet"
    )
    parser.add_argument("--source-packet", type=Path, required=True)
    parser.add_argument("--processed-audio-dir", type=Path, required=True)
    parser.add_argument("--output-packet", type=Path, required=True)
    args = parser.parse_args()

    source_packet = args.source_packet.resolve()
    processed_audio_dir = args.processed_audio_dir.resolve()
    manifest = json.loads(
        (source_packet / "tasks.json").read_text(encoding="utf-8")
    )
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("Source packet has no calls")
    processed_audio_dir.mkdir(parents=True, exist_ok=True)
    for call in calls:
        source = source_packet / str(call["audio_file"])
        write_level_normalized_wav(
            source,
            processed_audio_dir / f"{call['call_id']}.wav",
        )

    result = build_preprocessed_packet(
        source_packet=source_packet,
        processed_audio_dir=processed_audio_dir,
        output_packet=args.output_packet,
        transform=TRANSFORM,
    )
    print(
        json.dumps(
            {
                "output_packet": str(args.output_packet.resolve()),
                "call_count": result["call_count"],
                "audio_duration_sec": result["audio_duration_sec"],
                "transform": TRANSFORM,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
