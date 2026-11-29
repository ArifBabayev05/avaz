from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from azcall.evaluation import gold_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor, tokenize
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _gold_tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Locate correct Gold alternatives inside residual STT candidates"
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--include-revealed",
        action="store_true",
        help="Include Gold revealed for training; blind evaluation excludes it",
    )
    parser.add_argument(
        "--core-candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    draft_gold_root = packet / "gold" / "drafts" / args.owner_reviewer
    use_owner_drafts = draft_gold_root.is_dir()
    gold_root = (
        draft_gold_root
        if use_owner_drafts
        else packet / "gold" / "owner-reviewed" / args.owner_reviewer
    )
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    if use_owner_drafts:
        quality = audit_saved_gold(packet, annotator=args.owner_reviewer)
        readiness = (
            "ready_for_training_review_call_ids"
            if args.include_revealed
            else "ready_for_blind_evaluation_review_call_ids"
        )
        eligible = set(quality[readiness])
        tasks = [task for task in tasks if str(task["call_id"]) in eligible]
    candidate_sets = [*args.core_candidate_set, *args.candidate_set]
    core_names = {name for name, _directory in args.core_candidate_set}
    support_counts = Counter()
    incremental_counts = Counter()
    support_sizes = Counter()
    totals = Counter()
    calls = []
    for raw in tasks:
        call_id = str(raw["call_id"])
        source_id = str(raw.get("source_id") or "")
        gold = read_source_verified_json(
            gold_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Gold",
        )
        if use_owner_drafts:
            gold, _normalization_audit = normalize_owner_gold(
                gold,
                allow_revealed_for_training=args.include_revealed,
            )
        reference = gold_tokens(gold)
        anchor_result = read_source_verified_json(
            anchor_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Anchor prediction",
        )
        anchor = tokenize(result_text(anchor_result))
        aligned_gold, gold_gaps = _align_to_anchor(anchor, _gold_tokens(reference))
        alignments = {}
        gaps = {}
        for name, directory in candidate_sets:
            result = read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Candidate {name}",
            )
            candidate = tokenize(result_text(result))
            if candidate:
                aligned, candidate_gaps = _align_to_anchor(anchor, candidate)
                alignments[name] = aligned
            else:
                candidate_gaps = {}
                alignments[name] = None
            gaps[name] = candidate_gaps

        call_correctable = 0
        call_incremental = 0
        for position, current in enumerate(anchor):
            target = aligned_gold[position]
            current_key = current.normalized
            target_key = None if target is None else target.normalized
            if current_key == target_key:
                continue
            totals["wrong_anchor_slots"] += 1
            supporters = {
                name
                for name, aligned in alignments.items()
                if aligned is not None
                if (
                    None if aligned[position] is None else aligned[position].normalized
                )
                == target_key
            }
            if not supporters:
                continue
            totals["candidate_correctable_slots"] += 1
            call_correctable += 1
            support_sizes[len(supporters)] += 1
            for name in supporters:
                support_counts[name] += 1
            if not (supporters & core_names):
                totals["incremental_beyond_core_slots"] += 1
                call_incremental += 1
                for name in supporters:
                    incremental_counts[name] += 1

        for position, gold_gap in gold_gaps.items():
            target_key = tuple(token.normalized for token in gold_gap)
            if not target_key:
                continue
            totals["missing_gold_gap_words"] += len(target_key)
            supporters = {
                name
                for name, candidate_gaps in gaps.items()
                if tuple(
                    token.normalized for token in candidate_gaps.get(position, [])
                )
                == target_key
            }
            if supporters:
                totals["candidate_correctable_gap_words"] += len(target_key)
        calls.append(
            {
                "call_id": call_id,
                "correctable_anchor_slots": call_correctable,
                "incremental_beyond_core_slots": call_incremental,
            }
        )

    report = {
        "core_candidates": sorted(core_names),
        "candidate_count": len(candidate_sets),
        "call_count": len(tasks),
        "single_owner_provisional": use_owner_drafts,
        "blind_only": use_owner_drafts and not args.include_revealed,
        "totals": dict(totals),
        "support_size_distribution": dict(sorted(support_sizes.items())),
        "candidate_correct_target_support": dict(support_counts.most_common()),
        "incremental_correct_target_support_beyond_core": dict(
            incremental_counts.most_common()
        ),
        "calls": calls,
    }
    rendered = json.dumps(report, ensure_ascii=True, indent=2) + "\n"
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        os.replace(temporary, output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
