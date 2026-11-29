from __future__ import annotations

"""Score one full-call prediction against matching clips in a Gold packet."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from azcall.annotation_packet import _clip_prediction
from azcall.audio import AudioInspector
from azcall.evaluation import evaluate_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    prediction = json.loads(args.prediction.read_text(encoding="utf-8"))
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows = []
    total_errors = total_words = 0
    for task in tasks["calls"]:
        provenance = task.get("clip_provenance", {})
        if provenance.get("original_source_id") != args.source_id:
            continue
        gold = json.loads((packet / "gold/owner-reviewed/reviewer-a" / f"{task['call_id']}.json").read_text(encoding="utf-8"))
        audio = packet / task["audio_file"]
        clipped = _clip_prediction(
            prediction,
            start=float(provenance["source_start"]),
            end=float(provenance["source_end"]),
            source_id=str(task["source_id"]),
            call_id=str(task["call_id"]),
            audio_profile=asdict(AudioInspector().inspect(audio)),
        )
        metrics = evaluate_prediction(clipped, gold)
        errors = metrics["word_errors"]
        total_errors += errors["substitutions"] + errors["deletions"] + errors["insertions"]
        total_words += errors["reference_words"]
        rows.append({"call_id": task["call_id"], "metrics": metrics})
    payload = {
        "source_id": args.source_id,
        "clip_count": len(rows),
        "micro_word_accuracy": round(1 - total_errors / max(1, total_words), 6),
        "reference_words": total_words,
        "calls": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in payload if key != "calls"}))


if __name__ == "__main__":
    main()
