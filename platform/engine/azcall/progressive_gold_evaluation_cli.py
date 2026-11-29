from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .progressive_gold_evaluation import evaluate_progressive_gold


def _candidate(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Use LABEL=/path/to/predictions")
    return label.strip(), Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Provisionally compare candidates on quality-ready saved Gold"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate", action="append", type=_candidate, required=True)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = dict(args.candidate)
    if len(candidates) != len(args.candidate):
        raise ValueError("Candidate labels must be unique")
    report = evaluate_progressive_gold(
        packet=args.packet,
        candidate_dirs=candidates,
        annotator=args.annotator,
        blind_only=not args.include_revealed,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "calls": report["common_evaluated_call_ids"],
                "candidate_set_complete": report["candidate_set_complete"],
                "totals": {
                    label: model["totals"]
                    for label, model in report["models"].items()
                },
                "promotion_allowed": report["promotion_allowed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
