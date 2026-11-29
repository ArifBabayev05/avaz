from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.stratified_evaluation import summarize


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize Gold word accuracy by agreement difficulty tier"
    )
    parser.add_argument("evaluation")
    parser.add_argument("agreement_audit")
    parser.add_argument("--output")
    args = parser.parse_args()

    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    agreement_audit = json.loads(
        Path(args.agreement_audit).read_text(encoding="utf-8")
    )
    report = summarize(evaluation, agreement_audit)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
