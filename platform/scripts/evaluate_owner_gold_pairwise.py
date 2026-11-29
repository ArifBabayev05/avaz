#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.pairwise_fusion_evaluation import (  # noqa: E402
    evaluate_owner_gold_pairwise,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Source-group cross-validate two STT results on owner Gold"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--reviewer", default="reviewer-a")
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--second-fallback-to-first", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_owner_gold_pairwise(
        packet=args.packet.resolve(),
        first_dir=args.first.resolve(),
        second_dir=args.second.resolve(),
        reviewer=args.reviewer,
        selected_call_ids=set(args.call),
        second_fallback_to_first=args.second_fallback_to_first,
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
                "clip_count": result["clip_count"],
                "expected_clip_count": result["expected_clip_count"],
                "operationally_complete": result["operationally_complete"],
                "missing_call_ids": result["missing_call_ids"],
                "second_provider_complete": result["second_provider_complete"],
                "second_fallback_call_ids": result["second_fallback_call_ids"],
                "source_group_count": result["source_group_count"],
                "comparison": result["comparison"],
                "cross_validated_vs_first": result["cross_validated_vs_first"],
                "promotion_allowed": result["promotion_allowed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
