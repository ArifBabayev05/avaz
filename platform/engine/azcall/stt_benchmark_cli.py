from __future__ import annotations

import argparse
import json
from pathlib import Path

from .stt_benchmark import (
    compare_result_directories,
    load_candidates,
    run_faster_whisper_packet,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible Azerbaijani STT candidate benchmarks"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run-faster-whisper")
    run.add_argument("--registry", default="engine/stt-candidates.json")
    run.add_argument("--candidate", required=True)
    run.add_argument("--model")
    run.add_argument("--packet", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--compute-type", default="float16")
    run.add_argument("--cpu-threads", type=int, default=16)
    run.add_argument("--resampler", choices=("linear", "swr"), default="swr")
    run.add_argument("--context-prompt")
    run.add_argument("--calls", nargs="+")
    run.add_argument("--limit", type=int)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument("--output")

    args = parser.parse_args()
    if args.command == "compare":
        result = compare_result_directories(args.left, args.right)
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
        print(rendered)
        return

    candidates = load_candidates(args.registry)
    try:
        candidate = candidates[args.candidate]
    except KeyError as error:
        raise SystemExit(f"Unknown candidate: {args.candidate}") from error
    result = run_faster_whisper_packet(
        packet_dir=args.packet,
        output_dir=args.output_dir,
        candidate=candidate,
        model=args.model or candidate.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        resampler=args.resampler,
        context_prompt=args.context_prompt,
        call_ids=set(args.calls) if args.calls else None,
        limit=args.limit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
