from __future__ import annotations

import argparse
import json
from pathlib import Path

from .consensus import evaluate_role_consensus


def _named_prediction(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=PATH")
    return name.strip(), Path(raw_path.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PII-free operator/customer role consensus for AzCall results"
    )
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        type=_named_prediction,
        metavar="MODEL=PATH",
        help="Named prediction JSON; repeat for at least two models",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-agreeing-models", type=int, default=2)
    parser.add_argument("--min-mean-confidence", type=float, default=0.75)
    args = parser.parse_args()

    predictions: dict[str, dict] = {}
    for name, path in args.prediction:
        if name in predictions:
            parser.error(f"Duplicate model name: {name}")
        predictions[name] = json.loads(path.read_text(encoding="utf-8"))
    if len(predictions) < 2:
        parser.error("At least two --prediction values are required")

    report = evaluate_role_consensus(
        predictions,
        min_agreeing_models=args.min_agreeing_models,
        min_mean_confidence=args.min_mean_confidence,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "decision": report.decision}))


if __name__ == "__main__":
    main()
