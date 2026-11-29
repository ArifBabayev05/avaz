from __future__ import annotations

import argparse
import json

from .stt_candidate_audit import run_candidate_audit


def _candidate(value: str) -> tuple[str, str]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("candidate must use NAME=PATH")
    return name.strip(), path.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit multiple STT outputs without claiming transcript accuracy"
    )
    parser.add_argument("--candidate", action="append", type=_candidate, required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    candidate_directories = dict(args.candidate)
    if len(candidate_directories) != len(args.candidate):
        raise SystemExit("Candidate names must be unique")
    report = run_candidate_audit(
        candidate_directories,
        args.output,
        call_ids=set(args.calls) if args.calls else None,
    )
    print(
        json.dumps(
            {
                "clip_count": report["clip_count"],
                "models": report["models"],
                "digit_sequences_exact_clip_count": report[
                    "digit_sequences_exact_clip_count"
                ],
                "accuracy_status": report["accuracy_status"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
