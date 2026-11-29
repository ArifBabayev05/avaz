from __future__ import annotations

import argparse
import json

from .elevenlabs_realtime_stt import run, run_packet
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ElevenLabs Scribe v2 Realtime on audio or a benchmark packet"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--packet")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--model", default="scribe_v2_realtime")
    parser.add_argument(
        "--language-code",
        default="aze",
        help="ISO language code; use 'auto' to omit the hint",
    )
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--no-pace", action="store_true")
    parser.add_argument("--keyterm", action="append", default=[])
    parser.add_argument("--receive-timeout-sec", type=float, default=20.0)
    parser.add_argument("--overall-timeout-sec", type=float)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    api_key = (load_env_value("ELEVENLABS_API_KEY", args.env_file) or "").strip()
    if not api_key:
        raise SystemExit("ELEVENLABS_API_KEY is missing from the local env file")
    language_code = (
        None if args.language_code.strip().lower() == "auto" else args.language_code
    )
    common = {
        "api_key": api_key,
        "model_id": args.model,
        "language_code": language_code,
        "chunk_ms": args.chunk_ms,
        "pace_audio": not args.no_pace,
        "keyterms": args.keyterm,
        "receive_timeout_sec": args.receive_timeout_sec,
        "overall_timeout_sec": args.overall_timeout_sec,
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
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return
    if args.calls:
        raise SystemExit("--calls is only valid with --packet")
    if not args.output:
        raise SystemExit("--output is required with --audio")
    result = run(
        audio_path=args.audio,
        output_path=args.output,
        **common,
    )
    print(json.dumps(result["summary"], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
