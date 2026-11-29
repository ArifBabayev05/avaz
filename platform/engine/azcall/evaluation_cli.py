from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import evaluate_prediction


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an AzCall result against a human gold transcript"
    )
    parser.add_argument("prediction")
    parser.add_argument("gold")
    parser.add_argument("--output")
    parser.add_argument("--diarization-frame-sec", type=float, default=0.02)
    parser.add_argument("--diarization-collar-sec", type=float, default=0.25)
    args = parser.parse_args()
    prediction = json.loads(Path(args.prediction).read_text(encoding="utf-8"))
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    result = evaluate_prediction(
        prediction,
        gold,
        diarization_frame_sec=args.diarization_frame_sec,
        diarization_collar_sec=args.diarization_collar_sec,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
