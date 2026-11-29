from __future__ import annotations

"""Build source-verified, quality-ready Gold examples for prompt adaptation."""

import argparse
import hashlib
import json
from pathlib import Path

from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.transcript_adjudicator import result_text


def _gold_text(gold: dict) -> str:
    segments = sorted(
        gold.get("segments", []), key=lambda row: float(row.get("start", 0.0))
    )
    return " ".join(
        str(segment.get("text", "")).strip()
        for segment in segments
        if str(segment.get("text", "")).strip()
    )


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    candidate_dir = args.candidate_dir.resolve()
    quality = audit_saved_gold(packet, annotator=args.annotator)
    readiness_key = (
        "ready_for_training_review_call_ids"
        if args.include_revealed
        else "ready_for_blind_evaluation_review_call_ids"
    )
    eligible = set(quality[readiness_key])
    manifest_path = packet / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    examples = []
    skipped = []
    for task in manifest.get("calls", []):
        call_id = str(task["call_id"])
        if call_id not in eligible:
            continue
        source_id = str(task["source_id"])
        prediction = read_source_verified_json(
            candidate_dir / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Gold adaptation candidate",
        )
        gold_path = packet / "gold" / "drafts" / args.annotator / f"{call_id}.json"
        raw_gold = json.loads(gold_path.read_text(encoding="utf-8"))
        gold, normalization = normalize_owner_gold(
            raw_gold, allow_revealed_for_training=args.include_revealed
        )
        candidate_text = result_text(prediction)
        verified_text = _gold_text(gold)
        if not candidate_text.strip() or not verified_text.strip():
            skipped.append(
                {
                    "example_id": call_id,
                    "reason": "empty_candidate_or_verified_speech",
                }
            )
            continue
        examples.append(
            {
                "example_id": call_id,
                "source_id": source_id,
                "source_group": str(
                    (task.get("clip_provenance") or {}).get("original_source_id")
                    or source_id
                ),
                "candidate_text": candidate_text,
                "verified_text": verified_text,
                "normalization_digest": _digest(normalization),
            }
        )
    if not examples:
        parser.error("No quality-ready Gold examples were found")
    payload = {
        "schema_version": 1,
        "report_type": "independent_owner_gold_prompt_adaptation_examples",
        "source_packet": str(packet),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "candidate_dir": str(candidate_dir),
        "annotator": args.annotator,
        "revealed_examples_included": args.include_revealed,
        "example_count": len(examples),
        "source_group_count": len({row["source_group"] for row in examples}),
        "skipped_example_count": len(skipped),
        "skipped_examples": skipped,
        "examples_digest": _digest(examples),
        "examples": examples,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "examples"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
