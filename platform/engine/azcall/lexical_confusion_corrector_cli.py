from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .gold_quality import audit_saved_gold
from .lexical_confusion_corrector import apply_lexical_rules, train_lexical_rules
from .owner_gold import normalize_owner_gold
from .prediction_set_validation import read_source_verified_json
from .transcript_adjudicator import result_text


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _gold_text(gold: dict) -> str:
    return " ".join(
        str(segment.get("text", "")).strip()
        for segment in sorted(
            gold.get("segments", []), key=lambda item: float(item.get("start", 0.0))
        )
        if str(segment.get("text", "")).strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or apply source-group guarded lexical ASR corrections"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("packet", type=Path)
    train.add_argument("--candidate-dir", type=Path, required=True)
    train.add_argument("--annotator", default="owner")
    train.add_argument("--include-revealed", action="store_true")
    train.add_argument("--min-count", type=int, default=2)
    train.add_argument("--min-source-groups", type=int, default=2)
    train.add_argument("--min-precision", type=float, default=0.75)
    train.add_argument("--min-token-length", type=int, default=3)
    train.add_argument("--output", type=Path, required=True)
    apply = subparsers.add_parser("apply")
    apply.add_argument("packet", type=Path)
    apply.add_argument("--candidate-dir", type=Path, required=True)
    apply.add_argument("--rules", type=Path, required=True)
    apply.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    if args.command == "train":
        quality = audit_saved_gold(packet, annotator=args.annotator)
        readiness = (
            "ready_for_training_review_call_ids"
            if args.include_revealed
            else "ready_for_blind_evaluation_review_call_ids"
        )
        eligible = set(quality[readiness])
        examples = []
        for task in tasks:
            call_id = str(task["call_id"])
            if call_id not in eligible:
                continue
            source_id = str(task["source_id"])
            prediction = read_source_verified_json(
                args.candidate_dir.resolve() / f"{call_id}.json",
                expected_source_id=source_id,
                artifact="Lexical correction training candidate",
            )
            raw_gold = json.loads(
                (
                    packet
                    / "gold"
                    / "drafts"
                    / args.annotator
                    / f"{call_id}.json"
                ).read_text(encoding="utf-8")
            )
            gold, _audit = normalize_owner_gold(
                raw_gold, allow_revealed_for_training=args.include_revealed
            )
            source_group = str(
                (task.get("clip_provenance") or {}).get("original_source_id")
                or source_id
            )
            examples.append((source_group, _gold_text(gold), result_text(prediction)))
        rule_set = train_lexical_rules(
            examples,
            min_count=args.min_count,
            min_source_groups=args.min_source_groups,
            min_precision=args.min_precision,
            min_token_length=args.min_token_length,
        )
        rule_set["training_packet"] = str(packet)
        rule_set["training_candidate_dir"] = str(args.candidate_dir.resolve())
        rule_set["training_annotator"] = args.annotator
        _write(args.output.resolve(), rule_set)
        print(json.dumps({"output": str(args.output.resolve()), "rules": rule_set["rules"]}, ensure_ascii=False, indent=2))
        return

    rule_set = json.loads(args.rules.resolve().read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    rows = []
    for task in tasks:
        call_id = str(task["call_id"])
        source_id = str(task["source_id"])
        prediction = read_source_verified_json(
            args.candidate_dir.resolve() / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Lexical correction candidate",
        )
        result = apply_lexical_rules(prediction, rule_set)
        _write(output / f"{call_id}.json", result)
        rows.append(
            {
                "call_id": call_id,
                **result["lexical_confusion_correction"],
            }
        )
    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "method": "source_group_guarded_lexical_confusion_application_v1",
            "call_count": len(rows),
            "calls": rows,
            "rules_file": str(args.rules.resolve()),
            "promotion_allowed": False,
        },
    )


if __name__ == "__main__":
    main()

