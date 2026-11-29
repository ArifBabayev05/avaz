from __future__ import annotations

import argparse
import json

from .azure_openai_stt import run, run_packet
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Azure AI Foundry gpt-4o-transcribe models (billed to Azure credits)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--packet")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument(
        "--deployment",
        default="gpt-4o-transcribe",
        help="gpt-4o-transcribe, gpt-4o-mini-transcribe or gpt-4o-transcribe-diarize",
    )
    parser.add_argument("--language", default="az")
    parser.add_argument("--prompt", help="Optional vocabulary/context prompt")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    args = parser.parse_args()

    endpoint = load_env_value("AZURE_OPENAI_ENDPOINT", args.env_file)
    api_key = load_env_value("AZURE_OPENAI_API_KEY", args.env_file)
    if not endpoint or not api_key:
        raise SystemExit(
            "AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY are missing. Put them in "
            "the local .env file; do not pass secrets on the command line."
        )
    if args.packet:
        if not args.output_dir:
            raise SystemExit("--output-dir is required with --packet")
        result = run_packet(
            packet_dir=args.packet,
            output_dir=args.output_dir,
            endpoint=endpoint,
            api_key=api_key,
            deployment=args.deployment,
            language=args.language,
            prompt=args.prompt,
            timeout_sec=args.timeout_sec,
            call_ids=set(args.calls) if args.calls else None,
        )
        print(json.dumps({k: v for k, v in result.items() if k != "calls"}, indent=2))
        return
    if not args.output:
        raise SystemExit("--output is required with --audio")
    result = run(
        audio_path=args.audio,
        output_path=args.output,
        endpoint=endpoint,
        api_key=api_key,
        deployment=args.deployment,
        language=args.language,
        prompt=args.prompt,
        timeout_sec=args.timeout_sec,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
