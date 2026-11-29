from __future__ import annotations

import argparse
import json
from pathlib import Path

from .review_evaluation import evaluate_review_packet


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=DIRECTORY")
    return name.strip(), Path(raw_path.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate packet models against complete adjudicated gold"
    )
    parser.add_argument("packet")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model name stored in the packet; repeat to compare models",
    )
    parser.add_argument(
        "--owner-reviewer",
        help=(
            "Evaluate a complete blind draft from one owner-reviewer. "
            "Results remain internal calibration evidence, not independent adjudication."
        ),
    )
    parser.add_argument(
        "--prediction-set",
        action="append",
        type=_named_directory,
        default=[],
        metavar="MODEL=DIRECTORY",
        help="Evaluate an additional call_XX.json prediction directory",
    )
    args = parser.parse_args()
    try:
        result = evaluate_review_packet(
            Path(args.packet),
            args.model,
            owner_reviewer=args.owner_reviewer,
            prediction_sets=dict(args.prediction_set),
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
