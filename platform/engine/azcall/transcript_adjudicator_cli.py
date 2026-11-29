from __future__ import annotations

import argparse
import json

from .openrouter_stt import load_env_value
from .transcript_adjudicator import DEFAULT_MODEL, run, run_consensus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Conservatively adjudicate text disagreements across STT results"
    )
    parser.add_argument("--result", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--primary-index", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.82)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-sec", type=float, default=1.0)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--consensus-only",
        action="store_true",
        help="Use deterministic multi-model consensus without an LLM API call",
    )
    args = parser.parse_args()

    if args.consensus_only:
        result = run_consensus(
            result_paths=args.result,
            output_path=args.output,
            primary_index=args.primary_index,
            min_confidence=args.min_confidence,
            force=args.force,
        )
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
        return

    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is missing. Put it in the local .env file; "
            "do not pass secrets on the command line."
        )
    result = run(
        result_paths=args.result,
        output_path=args.output,
        model=args.model,
        api_key=api_key,
        primary_index=args.primary_index,
        min_confidence=args.min_confidence,
        timeout_sec=args.timeout_sec,
        max_tokens=args.max_tokens,
        max_attempts=args.max_attempts,
        retry_delay_sec=args.retry_delay_sec,
        force=args.force,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
