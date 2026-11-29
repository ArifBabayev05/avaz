from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from azcall.evaluation import edit_counts, gold_tokens, prediction_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def _prediction_rover_tokens(result: dict) -> list[RoverToken]:
    return _tokens(prediction_tokens(result))


def _counts(reference: list[str], hypothesis: list[str]) -> Counter:
    edits = edit_counts(reference, hypothesis)
    return Counter(
        substitutions=edits.substitutions,
        deletions=edits.deletions,
        insertions=edits.insertions,
        errors=edits.substitutions + edits.deletions + edits.insertions,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure the anchored selector oracle available in STT candidates"
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument(
        "--gold-dir",
        help="Optional explicit Gold directory (for provisional draft diagnostics)",
    )
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Also write the report as JSON so the diagnostic can be audited later",
    )
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    draft_gold_root = packet / "gold" / "drafts" / args.owner_reviewer
    use_owner_drafts = args.gold_dir is None and draft_gold_root.is_dir()
    gold_root = (
        Path(args.gold_dir).resolve()
        if args.gold_dir
        else draft_gold_root
        if use_owner_drafts
        else packet / "gold" / "owner-reviewed" / args.owner_reviewer
    )
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    totals = Counter()
    rows = []
    calls = tasks.get("calls", [])
    if use_owner_drafts:
        quality = audit_saved_gold(packet, annotator=args.owner_reviewer)
        readiness = (
            "ready_for_training_review_call_ids"
            if args.include_revealed
            else "ready_for_blind_evaluation_review_call_ids"
        )
        eligible = set(quality[readiness])
        calls = [call for call in calls if str(call["call_id"]) in eligible]
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call.get("source_id") or "")
        gold = read_source_verified_json(
            gold_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Gold",
        )
        if use_owner_drafts:
            gold, _normalization_audit = normalize_owner_gold(
                gold, allow_revealed_for_training=args.include_revealed
            )
        reference = gold_tokens(gold)
        anchor_result = read_source_verified_json(
            anchor_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Anchor prediction",
        )
        anchor = _prediction_rover_tokens(anchor_result)
        aligned_gold, gold_gaps = _align_to_anchor(anchor, _tokens(reference))

        candidate_alignments = []
        candidate_gaps = []
        for name, directory in args.candidate_set:
            result = read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Candidate {name}",
            )
            aligned, gaps = _align_to_anchor(anchor, _prediction_rover_tokens(result))
            candidate_alignments.append(aligned)
            candidate_gaps.append(gaps)

        oracle: list[RoverToken] = []
        accessible_anchor_targets = 0
        accessible_gold_gap_words = 0
        for position in range(len(anchor) + 1):
            gold_gap = gold_gaps.get(position, [])
            gold_gap_key = tuple(token.normalized for token in gold_gap)
            candidate_gap_keys = {
                tuple(token.normalized for token in gaps.get(position, []))
                for gaps in candidate_gaps
            }
            if gold_gap_key and gold_gap_key in candidate_gap_keys:
                oracle.extend(gold_gap)
                accessible_gold_gap_words += len(gold_gap)
            if position == len(anchor):
                continue
            target = aligned_gold[position]
            target_key = None if target is None else target.normalized
            candidate_keys = {
                None if aligned[position] is None else aligned[position].normalized
                for aligned in candidate_alignments
            }
            if target_key in candidate_keys:
                accessible_anchor_targets += 1
                if target is not None:
                    oracle.append(target)
            else:
                oracle.append(anchor[position])

        anchor_words = prediction_tokens(anchor_result)
        oracle_words = [token.normalized for token in oracle]
        anchor_counts = _counts(reference, anchor_words)
        oracle_counts = _counts(reference, oracle_words)
        totals.update({f"anchor_{key}": value for key, value in anchor_counts.items()})
        totals.update({f"oracle_{key}": value for key, value in oracle_counts.items()})
        totals["reference_words"] += len(reference)
        totals["anchor_positions"] += len(anchor)
        totals["accessible_anchor_targets"] += accessible_anchor_targets
        totals["accessible_gold_gap_words"] += accessible_gold_gap_words
        rows.append(
            {
                "call_id": call_id,
                "anchor_errors": anchor_counts["errors"],
                "oracle_errors": oracle_counts["errors"],
                "improvement": anchor_counts["errors"] - oracle_counts["errors"],
            }
        )

    reference_words = totals["reference_words"]
    report = {
        "schema_version": 1,
        "report_type": "gold_anchored_selector_oracle",
        "diagnostic_only": True,
        "anchor_directory": str(anchor_root),
        "candidates": [
            {"name": name, "directory": str(directory)}
            for name, directory in args.candidate_set
        ],
        "candidate_count": len(args.candidate_set),
        "reference_words": reference_words,
        "anchor": {
            "substitutions": totals["anchor_substitutions"],
            "deletions": totals["anchor_deletions"],
            "insertions": totals["anchor_insertions"],
            "errors": totals["anchor_errors"],
            "micro_word_accuracy": round(
                1 - totals["anchor_errors"] / reference_words, 4
            ),
        },
        "anchored_selector_oracle": {
            "substitutions": totals["oracle_substitutions"],
            "deletions": totals["oracle_deletions"],
            "insertions": totals["oracle_insertions"],
            "errors": totals["oracle_errors"],
            "micro_word_accuracy": round(
                1 - totals["oracle_errors"] / reference_words, 4
            ),
            "accessible_anchor_targets": totals["accessible_anchor_targets"],
            "anchor_positions": totals["anchor_positions"],
            "accessible_gold_gap_words": totals["accessible_gold_gap_words"],
        },
        "calls": rows,
        "note": (
            "This is a Gold-accessible diagnostic ceiling, not a deployable "
            "selector score. It uses the reference transcript to choose among "
            "candidate tokens after alignment."
        ),
    }
    rendered = json.dumps(report, ensure_ascii=True, indent=2) + "\n"
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
