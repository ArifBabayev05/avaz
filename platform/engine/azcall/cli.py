from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import AzCallPipeline, PipelineConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="azcall", description="Azerbaijani call-center audio intelligence pipeline"
    )
    parser.add_argument(
        "audio",
        help="Path to mono/stereo WAV, MP3, M4A, FLAC, OGG or another PyAV audio file",
    )
    parser.add_argument("--segmentation-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--operator-name")
    parser.add_argument(
        "--operator-channel",
        type=int,
        choices=(0, 1),
        help="Authoritative operator channel for a true two-leg stereo recording",
    )
    parser.add_argument(
        "--operator-enrollment",
        help=(
            "Local single-speaker operator enrollment clip; requires --operator-name "
            "and never serializes the biometric embedding"
        ),
    )
    parser.add_argument("--voice-min-similarity", type=float, default=0.65)
    parser.add_argument("--voice-min-margin", type=float, default=0.12)
    parser.add_argument("--voice-min-enrollment-sec", type=float, default=6.0)
    parser.add_argument("--model", default="turbo")
    parser.add_argument(
        "--fallback-model",
        help="Use this model only when the selected primary attempt has critical low confidence",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--resampler", choices=("linear", "swr"), default="linear")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--diarization-threads", type=int, default=8)
    parser.add_argument(
        "--overlap-probability-threshold",
        type=float,
        help=(
            "Enable conservative soft Pyannote overlap detection at this "
            "probability threshold (validated production value: 0.2)"
        ),
    )
    parser.add_argument("--force-retry", action="store_true")
    parser.add_argument(
        "--selective-repair",
        action="store_true",
        help="Experimentally re-decode bounded low-confidence regions",
    )
    parser.add_argument(
        "--allow-lexical-roles",
        action="store_true",
        help="Research only: emit heuristic operator/customer labels without identity proof",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = PipelineConfig(
        segmentation_model=args.segmentation_model,
        embedding_model=args.embedding_model,
        whisper_model=args.model,
        fallback_whisper_model=args.fallback_model,
        device=args.device,
        compute_type=args.compute_type,
        resampler=args.resampler,
        cpu_threads=args.cpu_threads,
        diarization_threads=args.diarization_threads,
        overlap_probability_threshold=args.overlap_probability_threshold,
        force_retry=args.force_retry,
        enable_selective_repair=args.selective_repair,
        voice_min_similarity=args.voice_min_similarity,
        voice_min_margin=args.voice_min_margin,
        voice_min_enrollment_sec=args.voice_min_enrollment_sec,
        require_verified_roles=not args.allow_lexical_roles,
    )
    result = AzCallPipeline(config).process(
        args.audio,
        args.operator_name,
        operator_enrollment_path=args.operator_enrollment,
        operator_channel=args.operator_channel,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "source_id": result.source_id,
                "selected_pass": result.selected_pass,
                "quality_decision": result.quality.decision,
                "quality_score": result.quality.score,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
