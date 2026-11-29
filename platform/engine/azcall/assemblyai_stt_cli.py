from __future__ import annotations

import argparse
import json

from .assemblyai_stt import run, run_packet
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AssemblyAI Universal-2 Azerbaijani pre-recorded STT"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--packet")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--no-diarization", action="store_true")
    parser.add_argument("--speakers-expected", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument("--poll-interval-sec", type=float, default=1.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-sec", type=float, default=1.0)
    parser.add_argument("--keep-provider-job", action="store_true")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    api_key = (load_env_value("ASSEMBLYAI_API_KEY", args.env_file) or "").strip()
    if not api_key:
        raise SystemExit(
            "ASSEMBLYAI_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    common = {
        "api_key": api_key,
        "diarize": not args.no_diarization,
        "speakers_expected": args.speakers_expected,
        "timeout_sec": args.timeout_sec,
        "poll_interval_sec": args.poll_interval_sec,
        "max_attempts": args.max_attempts,
        "retry_delay_sec": args.retry_delay_sec,
        "cleanup": not args.keep_provider_job,
    }
    if args.packet:
        if not args.output_dir:
            raise SystemExit("--output-dir is required with --packet")
        summary = run_packet(
            packet_dir=args.packet,
            output_dir=args.output_dir,
            call_ids=set(args.calls) if args.calls else None,
            force=args.force,
            **common,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not summary["operationally_complete"]:
            raise SystemExit(1)
        return
    if args.calls:
        raise SystemExit("--calls is only valid with --packet")
    if not args.output:
        raise SystemExit("--output is required with --audio")
    result = run(audio_path=args.audio, output_path=args.output, **common)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
