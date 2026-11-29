from __future__ import annotations

import argparse
import json
from pathlib import Path

from .annotation_packet import (
    create_annotation_packet,
    create_representative_annotation_packet,
    create_targeted_annotation_packet,
)


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=DIRECTORY")
    return name.strip(), Path(raw_path.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a tenant-private AzCall gold annotation packet"
    )
    parser.add_argument(
        "--prediction-set",
        action="append",
        required=True,
        type=_named_directory,
        metavar="MODEL=DIRECTORY",
        help="A result directory; repeat a model name to merge split directories",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--targeted-clips",
        type=int,
        help="Create this many disagreement-focused audio clips instead of full calls",
    )
    selection.add_argument(
        "--representative-clips",
        type=int,
        help="Create this many STT-independent representative speech clips",
    )
    parser.add_argument("--max-clips-per-call", type=int, default=4)
    parser.add_argument("--clip-context-sec", type=float, default=0.5)
    parser.add_argument("--minimum-clip-sec", type=float, default=3.0)
    parser.add_argument("--representative-clip-sec", type=float, default=12.0)
    parser.add_argument("--minimum-speech-ratio", type=float, default=0.45)
    parser.add_argument(
        "--exclude-packet",
        action="append",
        type=Path,
        default=[],
        help="Exclude source intervals already present in another review packet",
    )
    parser.add_argument(
        "--exclude-source-packet",
        action="append",
        type=Path,
        default=[],
        help="Exclude every original source call used by another review packet",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.representative_clips is not None:
        manifest = create_representative_annotation_packet(
            args.prediction_set,
            Path(args.output),
            clip_count=args.representative_clips,
            max_clips_per_call=args.max_clips_per_call,
            clip_duration_sec=args.representative_clip_sec,
            minimum_speech_ratio=args.minimum_speech_ratio,
            exclude_packet_dirs=args.exclude_packet,
            exclude_source_packet_dirs=args.exclude_source_packet,
            overwrite=args.overwrite,
        )
    elif args.targeted_clips is None:
        manifest = create_annotation_packet(
            args.prediction_set,
            Path(args.output),
            overwrite=args.overwrite,
        )
    else:
        manifest = create_targeted_annotation_packet(
            args.prediction_set,
            Path(args.output),
            clip_count=args.targeted_clips,
            max_clips_per_call=args.max_clips_per_call,
            context_sec=args.clip_context_sec,
            minimum_clip_sec=args.minimum_clip_sec,
            overwrite=args.overwrite,
        )
    print(
        json.dumps(
            {
                "output": args.output,
                "calls": manifest["call_count"],
                "audio_duration_sec": manifest["audio_duration_sec"],
                "targeted": bool(manifest.get("targeted")),
                "representative": bool(manifest.get("representative")),
                "private": True,
            }
        )
    )


if __name__ == "__main__":
    main()
