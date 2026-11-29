from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json

def _named_value(value: str) -> tuple[str, str]:
    name, separator, raw_value = value.partition("=")
    if not separator or not name.strip() or not raw_value.strip():
        raise argparse.ArgumentTypeError("Expected NAME=VALUE")
    return name.strip(), raw_value.strip()


def _candidate_value(value: str) -> tuple[str, str, Path]:
    candidate, separator, remainder = value.partition(":")
    corpus, separator_two, raw_path = remainder.partition("=")
    if (
        not separator
        or not separator_two
        or not candidate.strip()
        or not corpus.strip()
        or not raw_path.strip()
    ):
        raise argparse.ArgumentTypeError("Expected CANDIDATE:CORPUS=DIRECTORY")
    return candidate.strip(), corpus.strip(), Path(raw_path.strip()).resolve()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Gold-normalized, source-group-safe union packet for selector "
            "training without copying audio or using non-ready owner drafts"
        )
    )
    parser.add_argument("--packet", action="append", type=_named_value, required=True)
    parser.add_argument("--reviewer", action="append", type=_named_value, required=True)
    parser.add_argument("--anchor-dir", action="append", type=_named_value, required=True)
    parser.add_argument(
        "--candidate-set", action="append", type=_candidate_value, required=True
    )
    parser.add_argument("--output-packet", required=True)
    parser.add_argument("--output-anchor-dir", required=True)
    parser.add_argument("--output-candidate-root", required=True)
    args = parser.parse_args()

    packets = {name: Path(value).resolve() for name, value in args.packet}
    reviewers = dict(args.reviewer)
    anchors = {name: Path(value).resolve() for name, value in args.anchor_dir}
    if set(packets) != set(reviewers) or set(packets) != set(anchors):
        parser.error("Packet, reviewer and anchor corpus names must match exactly")

    candidate_sources: dict[str, dict[str, Path]] = defaultdict(dict)
    for candidate, corpus, directory in args.candidate_set:
        if corpus not in packets:
            parser.error(f"Unknown candidate corpus: {corpus}")
        candidate_sources[candidate][corpus] = directory
    for candidate, sources in candidate_sources.items():
        if set(sources) != set(packets):
            parser.error(
                f"Candidate {candidate} does not cover every corpus: "
                f"{sorted(set(packets) - set(sources))}"
            )

    output_packet = Path(args.output_packet).resolve()
    output_anchor = Path(args.output_anchor_dir).resolve()
    output_candidates = Path(args.output_candidate_root).resolve()
    gold_root = output_packet / "gold" / "owner-reviewed" / "union"
    union_tasks = []
    corpus_rows = []

    for corpus_name, packet in packets.items():
        reviewer = reviewers[corpus_name]
        tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
        draft_root = packet / "gold" / "drafts" / reviewer
        if not draft_root.is_dir():
            raise ValueError(f"Owner draft Gold is required for {corpus_name}")
        quality = audit_saved_gold(packet, annotator=reviewer)
        eligible = set(quality["ready_for_blind_evaluation_review_call_ids"])
        selected_tasks = [task for task in tasks if str(task["call_id"]) in eligible]
        if not selected_tasks:
            raise ValueError(f"No blind-ready calls for {corpus_name}")

        for task in selected_tasks:
            source_call_id = str(task["call_id"])
            source_id = str(task["source_id"])
            union_call_id = f"{corpus_name}_{source_call_id}"
            union_task = copy.deepcopy(task)
            union_task["call_id"] = union_call_id
            union_task["selector_union_provenance"] = {
                "corpus": corpus_name,
                "packet": str(packet),
                "source_call_id": source_call_id,
                "gold_reviewer": reviewer,
            }
            union_tasks.append(union_task)

            gold = read_source_verified_json(
                draft_root / f"{source_call_id}.json",
                expected_source_id=source_id,
                artifact=f"{corpus_name} Gold",
            )
            normalized_gold, normalization = normalize_owner_gold(
                gold,
                allow_revealed_for_training=False,
            )
            normalized_gold["selector_union_provenance"] = {
                "corpus": corpus_name,
                "source_call_id": source_call_id,
                "normalization": normalization,
            }
            _write_json_atomic(gold_root / f"{union_call_id}.json", normalized_gold)

            anchor = read_source_verified_json(
                anchors[corpus_name] / f"{source_call_id}.json",
                expected_source_id=source_id,
                artifact=f"{corpus_name} anchor",
            )
            anchor["call_id"] = union_call_id
            _write_json_atomic(output_anchor / f"{union_call_id}.json", anchor)

            for candidate, sources in candidate_sources.items():
                result = read_source_verified_json(
                    sources[corpus_name] / f"{source_call_id}.json",
                    expected_source_id=source_id,
                    artifact=f"{corpus_name}/{candidate}",
                )
                result["call_id"] = union_call_id
                _write_json_atomic(
                    output_candidates / candidate / f"{union_call_id}.json",
                    result,
                )

        corpus_rows.append(
            {
                "corpus": corpus_name,
                "packet": str(packet),
                "reviewer": reviewer,
                "eligible_call_count": len(selected_tasks),
                "eligible_call_ids": [str(task["call_id"]) for task in selected_tasks],
            }
        )

    _write_json_atomic(
        output_packet / "tasks.json",
        {
            "schema_version": 1,
            "calls": union_tasks,
            "selector_training_union": {
                "gold_used": True,
                "gold_use": "source-group-cross-validated-selector-training",
                "blind_ready_only": True,
                "audio_copied": False,
                "corpora": corpus_rows,
            },
        },
    )
    summary = {
        "schema_version": 1,
        "report_type": "selector_training_union",
        "output_packet": str(output_packet),
        "output_anchor_directory": str(output_anchor),
        "output_candidate_root": str(output_candidates),
        "call_count": len(union_tasks),
        "candidate_names": list(candidate_sources),
        "corpora": corpus_rows,
        "blind_ready_only": True,
        "source_group_cross_validation_required": True,
    }
    _write_json_atomic(output_packet / "union-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
