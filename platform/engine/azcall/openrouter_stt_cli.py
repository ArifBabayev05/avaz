from __future__ import annotations

import argparse
import json

from .openrouter_stt import (
    add_results_to_review_packet,
    analyze_results,
    discover_models,
    load_env_value,
    run_models,
)


DEFAULT_MODELS = [
    "openai/gpt-transcribe",
    "openai/gpt-4o-transcribe",
    "openai/gpt-4o-mini-transcribe",
    "google/chirp-3",
    "openai/whisper-large-v3",
    "openai/whisper-large-v3-turbo",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OpenRouter STT models")
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser("discover")
    discover.add_argument("--output")

    export_review = subparsers.add_parser("export-review")
    export_review.add_argument("--results-dir", required=True)
    export_review.add_argument("--packet-dir", required=True)
    export_review.add_argument("--call-id", required=True)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--results-dir", required=True)
    analyze.add_argument("--packet-dir", required=True)
    analyze.add_argument("--call-id", required=True)
    analyze.add_argument("--output")

    run = subparsers.add_parser("run")
    run.add_argument("--audio", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--models", nargs="+")
    run.add_argument(
        "--all-discovered",
        action="store_true",
        help="Run every model currently exposed by OpenRouter's transcription catalog",
    )
    run.add_argument("--language", default="az")
    run.add_argument("--env-file", default=".env")
    run.add_argument("--timeout-sec", type=float, default=90.0)

    args = parser.parse_args()
    if args.command == "discover":
        models = discover_models()
        rendered = json.dumps(models, ensure_ascii=False, indent=2)
        if args.output:
            from pathlib import Path

            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
        print(rendered)
        return

    if args.command == "export-review":
        result = add_results_to_review_packet(
            results_dir=args.results_dir,
            packet_dir=args.packet_dir,
            call_id=args.call_id,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "analyze":
        result = analyze_results(
            results_dir=args.results_dir,
            packet_dir=args.packet_dir,
            call_id=args.call_id,
            output_path=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    if args.all_discovered and args.models:
        raise SystemExit("Use either --models or --all-discovered, not both")
    models = (
        [model["id"] for model in discover_models()]
        if args.all_discovered
        else args.models or DEFAULT_MODELS
    )
    result = run_models(
        audio_path=args.audio,
        models=models,
        output_dir=args.output_dir,
        api_key=api_key,
        language=args.language,
        timeout_sec=args.timeout_sec,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
