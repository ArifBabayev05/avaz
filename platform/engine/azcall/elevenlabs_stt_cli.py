from __future__ import annotations

import argparse
import json

from .elevenlabs_stt import run, run_packet
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ElevenLabs Scribe v2 with native agent/customer roles"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--packet")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--language-code", default="aze")
    parser.add_argument("--model", default="scribe_v2")
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument(
        "--auto-speakers",
        action="store_true",
        help="Let Scribe infer speaker count; required for threshold tuning",
    )
    parser.add_argument("--diarization-threshold", type=float)
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Transcribe text without speaker separation or role detection",
    )
    parser.add_argument(
        "--keyterm",
        action="append",
        default=[],
        help="Bias recognition toward this word/phrase; may be repeated",
    )
    parser.add_argument("--no-role-detection", action="store_true")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    args = parser.parse_args()

    diarize = not args.no_diarization
    num_speakers = None if args.auto_speakers or not diarize else args.num_speakers
    diarization_threshold = args.diarization_threshold
    if diarize and num_speakers is None and diarization_threshold is None:
        diarization_threshold = 0.1

    api_key = load_env_value("ELEVENLABS_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit(
            "ELEVENLABS_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    if args.packet:
        if not args.output_dir:
            raise SystemExit("--output-dir is required with --packet")
        result = run_packet(
            packet_dir=args.packet,
            output_dir=args.output_dir,
            api_key=api_key,
            language_code=args.language_code,
            model_id=args.model,
            diarize=diarize,
            num_speakers=num_speakers,
            diarization_threshold=diarization_threshold,
            detect_speaker_roles=(
                diarize and not args.no_role_detection
            ),
            keyterms=args.keyterm,
            timeout_sec=args.timeout_sec,
            call_ids=set(args.calls) if args.calls else None,
        )
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return
    if not args.output:
        raise SystemExit("--output is required with --audio")
    result = run(
        audio_path=args.audio,
        output_path=args.output,
        api_key=api_key,
        language_code=args.language_code,
        model_id=args.model,
        diarize=diarize,
        num_speakers=num_speakers,
        diarization_threshold=diarization_threshold,
        detect_speaker_roles=diarize and not args.no_role_detection,
        keyterms=args.keyterm,
        timeout_sec=args.timeout_sec,
    )
    print(json.dumps(result["summary"], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
