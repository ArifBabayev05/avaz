from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.review_evaluation import evaluate_review_packet
from azcall.stratified_evaluation import summarize


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an external production prediction set against complete "
            "representative owner Gold and report agreement strata"
        )
    )
    parser.add_argument("packet")
    parser.add_argument("prediction_directory")
    parser.add_argument(
        "agreement_audit",
        nargs="?",
        help="Optional transcript-free agreement strata JSON",
    )
    parser.add_argument(
        "--owner-reviewer",
        help=(
            "Evaluate a single owner's draft provisionally. Omit this option "
            "to require independently adjudicated Gold."
        ),
    )
    parser.add_argument(
        "--label", default="production-anchor-v02"
    )
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    label = args.label.strip()
    try:
        result = evaluate_review_packet(
            packet,
            [label],
            owner_reviewer=args.owner_reviewer,
            prediction_sets={label: Path(args.prediction_directory)},
        )
    except ValueError as error:
        parser.error(str(error))
    metrics_path = packet / result["models"][label]["metrics_file"]
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    stratified = None
    strata_path = None
    if args.agreement_audit:
        agreement = json.loads(
            Path(args.agreement_audit).read_text(encoding="utf-8")
        )
        stratified = summarize(evaluation, agreement)
        strata_path = metrics_path.with_name("difficulty-strata.json")
        strata_path.write_text(
            json.dumps(stratified, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    payload = {
        "model": label,
        "evaluation_scope": result["evaluation_scope"],
        "gold_standard": result["gold_standard"],
        "metrics_file": str(metrics_path),
        "overall": (
            stratified["overall"] if stratified else evaluation["aggregate"]
        ),
        "promotion_gate": result["models"][label]["promotion_gate"],
    }
    if stratified and strata_path:
        payload["strata_file"] = str(strata_path)
        payload["strata"] = stratified["strata"]
    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
