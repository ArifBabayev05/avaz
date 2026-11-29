#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.annotation_packet import _clip_prediction  # noqa: E402
from azcall.audio import AudioInspector  # noqa: E402


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clip timestamped reconstructed-context predictions back to Gold calls"
    )
    parser.add_argument("sequence_packet", type=Path)
    parser.add_argument("sequence_predictions", type=Path)
    parser.add_argument("gold_packet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-label", default="gemini-3.5-transcribe-full-context-v1")
    args = parser.parse_args()
    sequence_packet = args.sequence_packet.resolve()
    sequence_predictions = args.sequence_predictions.resolve()
    gold_packet = args.gold_packet.resolve()
    output = args.output.resolve()
    sequences = json.loads(
        (sequence_packet / "tasks.json").read_text(encoding="utf-8")
    )
    gold_manifest = json.loads(
        (gold_packet / "tasks.json").read_text(encoding="utf-8")
    )
    gold_calls = {str(call["call_id"]): call for call in gold_manifest["calls"]}

    written: list[str] = []
    for sequence in sequences["calls"]:
        sequence_id = str(sequence["call_id"])
        prediction_path = sequence_predictions / f"{sequence_id}.json"
        if not prediction_path.is_file():
            parser.error(f"Missing sequence prediction: {sequence_id}")
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        if prediction.get("source_id") != sequence.get("source_id"):
            parser.error(f"Sequence source_id mismatch: {sequence_id}")
        timestamp_count = sum(
            word.get("start") is not None and word.get("end") is not None
            for segment in prediction.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
        )
        if timestamp_count == 0:
            parser.error(f"Sequence has no returned word timestamps: {sequence_id}")
        # The clipping helper's diarization contract uses integer speaker IDs,
        # while the live production result can expose labels such as speaker_0.
        # Normalize only the experimental copy; transcript roles stay untouched.
        prediction_for_clip = copy.deepcopy(prediction)
        speaker_ids: dict[str, int] = {}
        for turn in prediction_for_clip.get("diarization", {}).get("turns", []):
            raw_speaker = turn.get("speaker")
            try:
                turn["speaker"] = int(raw_speaker)
            except (TypeError, ValueError):
                key = str(raw_speaker)
                if key not in speaker_ids:
                    speaker_ids[key] = len(speaker_ids)
                turn["speaker"] = speaker_ids[key]
        provenance = sequence["context_provenance"]
        for member in provenance["members"]:
            call_id = str(member["call_id"])
            original = gold_calls.get(call_id)
            if original is None:
                parser.error(f"Unknown Gold member call: {call_id}")
            if str(member["source_id"]) != str(original["source_id"]):
                parser.error(f"Member source_id mismatch: {call_id}")
            clipped = _clip_prediction(
                prediction_for_clip,
                start=float(member["relative_start"]),
                end=float(member["relative_end"]),
                source_id=str(original["source_id"]),
                call_id=call_id,
                audio_profile=asdict(
                    AudioInspector().inspect(gold_packet / str(original["audio_file"]))
                ),
            )
            clipped["model"] = args.model_label
            clipped["context_provenance"] = {
                "sequence_call_id": sequence_id,
                "sequence_source_id": sequence["source_id"],
                "original_source_id": provenance["original_source_id"],
                "sequence_source_start": provenance["source_start"],
                "sequence_source_end": provenance["source_end"],
                "relative_start": member["relative_start"],
                "relative_end": member["relative_end"],
                "gap_duration_sec": provenance["gap_duration_sec"],
                "verified_overlap_duration_sec": provenance[
                    "verified_overlap_duration_sec"
                ],
            }
            _write_atomic(output / f"{call_id}.json", clipped)
            written.append(call_id)

    summary = {
        "schema_version": 1,
        "model": args.model_label,
        "sequence_count": len(sequences["calls"]),
        "call_count": len(written),
        "calls": sorted(written),
    }
    _write_atomic(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
