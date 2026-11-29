from __future__ import annotations

import argparse
import json

from .openrouter_stt import load_env_value
from .soniox_stt import DEFAULT_MODEL, domain_context, run, run_packet


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Soniox async v5 STT with speaker diarization"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--packet")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language-hint", action="append", default=[])
    parser.add_argument(
        "--language-hints-nonstrict",
        action="store_true",
        help="Bias toward supplied languages without restricting recognition",
    )
    parser.add_argument(
        "--auto-language",
        action="store_true",
        help="Omit language hints and let Soniox detect all spoken languages",
    )
    parser.add_argument("--context-term", action="append", default=[])
    parser.add_argument("--no-domain-context", action="store_true")
    parser.add_argument("--no-diarization", action="store_true")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument("--poll-interval-sec", type=float, default=1.0)
    args = parser.parse_args()

    api_key = load_env_value("SONIOX_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit(
            "SONIOX_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    context = None if args.no_domain_context else domain_context(args.context_term)
    if args.auto_language and args.language_hint:
        raise SystemExit("--auto-language cannot be combined with --language-hint")
    language_hints = [] if args.auto_language else (args.language_hint or ["az"])
    common = {
        "api_key": api_key,
        "model": args.model,
        "language_hints": language_hints,
        "language_hints_strict": not args.language_hints_nonstrict,
        "diarize": not args.no_diarization,
        "context": context,
        "timeout_sec": args.timeout_sec,
        "poll_interval_sec": args.poll_interval_sec,
    }
    if args.packet:
        if not args.output_dir:
            raise SystemExit("--output-dir is required with --packet")
        result = run_packet(
            packet_dir=args.packet,
            output_dir=args.output_dir,
            call_ids=set(args.calls) if args.calls else None,
            **common,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if not args.output:
        raise SystemExit("--output is required with --audio")
    result = run(audio_path=args.audio, output_path=args.output, **common)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
