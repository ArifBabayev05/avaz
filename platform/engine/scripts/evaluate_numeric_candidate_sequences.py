from __future__ import annotations

"""Compare source-verified numeric sequences against owner-reviewed Gold."""

import argparse
import json
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words, numeric_entities
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip())


def _candidate_entities(path: Path, source_id: str) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("source_id") != source_id:
        raise ValueError(f"Candidate source_id mismatch: {path}")
    declared = payload.get("numeric_entities")
    if isinstance(declared, list):
        entities = [str(token) for token in declared]
        if any(not token.startswith("num:") for token in entities):
            raise ValueError(f"Invalid declared numeric entity: {path}")
        return entities
    text = result_text(payload).strip()
    if not text:
        raise ValueError(f"Candidate transcript is empty: {path}")
    return numeric_entities(evaluation_words(text))


def _errors(reference: list[str], hypothesis: list[str]) -> dict:
    edits = edit_counts(reference, hypothesis)
    return {
        "substitutions": edits.substitutions,
        "deletions": edits.deletions,
        "insertions": edits.insertions,
        "errors": edits.substitutions + edits.deletions + edits.insertions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate",
        action="append",
        type=_named_directory,
        required=True,
        metavar="NAME=DIRECTORY",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    candidates = {name: path.resolve() for name, path in args.candidate}
    if len(candidates) != len(args.candidate):
        raise ValueError("Numeric candidate names must be unique")
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        gold_path = (
            packet
            / "gold"
            / "owner-reviewed"
            / args.reviewer
            / f"{call_id}.json"
        )
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        if gold.get("source_id") != source_id:
            raise ValueError(f"Gold source_id mismatch: {call_id}")
        reference = numeric_entities(
            evaluation_words(
                " ".join(str(segment["text"]) for segment in gold["segments"])
            )
        )
        errors = {
            name: _errors(
                reference,
                _candidate_entities(directory / f"{call_id}.json", source_id),
            )
            for name, directory in candidates.items()
        }
        rows.append(
            {
                "call_id": call_id,
                "source_group": str(
                    call.get("clip_provenance", {}).get("original_source_id", "")
                ),
                "reference_numeric_entities": len(reference),
                "candidates": errors,
                "oracle_errors": min(row["errors"] for row in errors.values()),
            }
        )

    reference_entities = sum(row["reference_numeric_entities"] for row in rows)
    aggregates = {}
    for name in candidates:
        errors = sum(row["candidates"][name]["errors"] for row in rows)
        aggregates[name] = {
            "errors": errors,
            "reference_numeric_entities": reference_entities,
            "micro_numeric_accuracy": round(
                1 - errors / max(reference_entities, 1), 4
            ),
        }
    oracle_errors = sum(row["oracle_errors"] for row in rows)
    result = {
        "schema_version": 1,
        "method": "source_verified_numeric_sequence_comparison_v1",
        "reviewer": args.reviewer,
        "clip_count": len(rows),
        "candidate_directories": {
            name: str(directory) for name, directory in candidates.items()
        },
        "aggregates": aggregates,
        "per_call_candidate_oracle": {
            "errors": oracle_errors,
            "reference_numeric_entities": reference_entities,
            "micro_numeric_accuracy": round(
                1 - oracle_errors / max(reference_entities, 1), 4
            ),
            "deployable": False,
        },
        "calls": rows,
        "promotion_allowed": False,
        "limitations": [
            "Owner-reviewed Gold is a single-annotator draft",
            "The packet is targeted toward difficult disagreement clips",
            "The oracle reads Gold and is not deployable",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps({"aggregates": aggregates, "oracle": result["per_call_candidate_oracle"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
