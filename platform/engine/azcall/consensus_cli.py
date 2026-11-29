from __future__ import annotations

import argparse
import json
from pathlib import Path

from .consensus import ConsensusThresholds, evaluate_consensus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PII-free consensus gate for two AzCall model results"
    )
    parser.add_argument("primary")
    parser.add_argument("secondary")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-token-agreement", type=float, default=0.82)
    parser.add_argument("--min-role-token-agreement", type=float, default=0.78)
    parser.add_argument("--max-word-count-delta-ratio", type=float, default=0.15)
    args = parser.parse_args()

    primary = json.loads(Path(args.primary).read_text(encoding="utf-8"))
    secondary = json.loads(Path(args.secondary).read_text(encoding="utf-8"))
    thresholds = ConsensusThresholds(
        min_token_agreement=args.min_token_agreement,
        min_role_token_agreement=args.min_role_token_agreement,
        max_word_count_delta_ratio=args.max_word_count_delta_ratio,
    )
    report = evaluate_consensus(primary, secondary, thresholds)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "decision": report.decision}))


if __name__ == "__main__":
    main()
