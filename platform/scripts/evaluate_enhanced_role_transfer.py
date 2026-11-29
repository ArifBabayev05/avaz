#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.preprocessed_role_evaluation import (  # noqa: E402
    evaluate_preprocessed_role_transfer,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate source-verified enhanced-audio role transfer"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--preprocessed-packet", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--role-aware", type=Path, required=True)
    parser.add_argument("--reviewer", default="reviewer-a")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_preprocessed_role_transfer(
        packet=args.packet.resolve(),
        preprocessed_packet=args.preprocessed_packet.resolve(),
        baseline_dir=args.baseline.resolve(),
        role_aware_dir=args.role_aware.resolve(),
        reviewer=args.reviewer,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "aggregate": result["aggregate"],
                "comparisons": result["comparisons"],
                "safety": result["safety"],
                "decision": result["decision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

