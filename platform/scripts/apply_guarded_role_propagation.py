#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.role_audit import apply_guarded_speaker_role_propagation  # noqa: E402
from azcall.transcript_adjudicator import result_text  # noqa: E402


def _word_texts(result: dict) -> list[str]:
    return [
        str(word.get("text", ""))
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the fail-closed speaker-role propagation audit candidate"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    predictions = args.predictions.resolve()
    output = args.output.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    changed_calls: list[dict] = []
    for call in manifest["calls"]:
        call_id = str(call["call_id"])
        source = predictions / f"{call_id}.json"
        if not source.is_file():
            parser.error(f"Missing prediction: {call_id}")
        before = json.loads(source.read_text(encoding="utf-8"))
        if before.get("source_id") != call.get("source_id"):
            parser.error(f"Prediction source_id mismatch: {call_id}")
        after = apply_guarded_speaker_role_propagation(before)
        if result_text(after) != result_text(before) or _word_texts(after) != _word_texts(before):
            parser.error(f"Role propagation changed transcript text: {call_id}")
        detail = after.get("role_audit")
        if not isinstance(detail, dict) or not detail:
            nested = after.get("ensemble", {}).get("role_audit")
            detail = nested if isinstance(nested, dict) else {}
        changed_segments = int(detail.get("speaker_role_propagated_segment_count") or 0)
        changed_words = int(detail.get("speaker_role_propagated_word_count") or 0)
        if changed_segments:
            changed_calls.append(
                {
                    "call_id": call_id,
                    "changed_segments": changed_segments,
                    "changed_words": changed_words,
                    "complement_inferred": bool(
                        detail.get("speaker_role_complement_inferred")
                    ),
                }
            )
        _write_atomic(output / f"{call_id}.json", after)

    summary = {
        "schema_version": 1,
        "call_count": len(manifest["calls"]),
        "changed_call_count": len(changed_calls),
        "changed_segment_count": sum(
            row["changed_segments"] for row in changed_calls
        ),
        "changed_word_count": sum(row["changed_words"] for row in changed_calls),
        "text_changed": False,
        "changed_calls": changed_calls,
        "accuracy_status": "awaiting_independent_adjudicated_gold",
    }
    _write_atomic(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
