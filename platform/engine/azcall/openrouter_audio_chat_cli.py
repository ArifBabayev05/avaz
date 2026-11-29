from __future__ import annotations

import argparse
import json

from .openrouter_audio_chat import (
    DEFAULT_DOMAIN_TERMS,
    discover_audio_models,
    normalize_domain_terms,
    run_models,
)
from .openrouter_stt import add_results_to_review_packet, load_env_value


DEFAULT_MODELS = [
    "google/gemini-3.7-flash",
    "google/gemini-3.1-pro-preview",
    "openai/gpt-audio",
    "mistralai/voxtral-small-24b-2507",
    "thinkingmachines/inkling",
    "meta/muse-spark-1.2",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark OpenRouter audio-input chat models as text-only STT"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser("discover")
    discover.add_argument("--output")

    export_review = subparsers.add_parser("export-review")
    export_review.add_argument("--results-dir", required=True)
    export_review.add_argument("--packet-dir", required=True)
    export_review.add_argument("--call-id", required=True)

    run = subparsers.add_parser("run")
    run.add_argument("--audio", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--models", nargs="+")
    run.add_argument("--env-file", default=".env")
    run.add_argument("--timeout-sec", type=float, default=240.0)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--role-aware", action="store_true")
    run.add_argument("--default-domain-context", action="store_true")
    run.add_argument("--domain-term", action="append", default=[])

    args = parser.parse_args()
    if args.command == "discover":
        rendered = json.dumps(
            discover_audio_models(), ensure_ascii=False, indent=2
        )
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
            label_prefix="Audio chat / ",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    default_terms = DEFAULT_DOMAIN_TERMS if args.default_domain_context else ()
    result = run_models(
        audio_path=args.audio,
        models=args.models or DEFAULT_MODELS,
        output_dir=args.output_dir,
        api_key=api_key,
        timeout_sec=args.timeout_sec,
        max_tokens=args.max_tokens,
        role_aware=args.role_aware,
        domain_terms=normalize_domain_terms(
            (*default_terms, *args.domain_term)
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
