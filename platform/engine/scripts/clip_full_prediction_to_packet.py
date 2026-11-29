from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from azcall.annotation_packet import _clip_prediction
from azcall.audio import AudioInspector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clip one timestamped full-call prediction to an existing packet"
    )
    parser.add_argument("packet")
    parser.add_argument("full_prediction")
    parser.add_argument("output")
    parser.add_argument(
        "--model",
        help="Override the clipped result model identity for cached ensemble reuse",
    )
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    packet_dir = Path(args.packet).resolve()
    prediction_source = Path(args.full_prediction).resolve()
    prediction_files = (
        sorted(
            path
            for path in prediction_source.glob("*.json")
            if path.name != "summary.json"
        )
        if prediction_source.is_dir()
        else [prediction_source]
    )
    predictions = [
        json.loads(path.read_text(encoding="utf-8")) for path in prediction_files
    ]
    predictions_by_source = {
        str(prediction.get("source_id", "")): prediction for prediction in predictions
    }
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            parser.error(f"Unknown selected calls: {', '.join(unknown)}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    output_dir = Path(args.output).resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        parser.error("Output directory is not empty; use --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    total_words = 0
    for call in calls:
        provenance = call.get("clip_provenance") or {}
        full_source_id = str(provenance.get("original_source_id", ""))
        prediction = predictions_by_source.get(full_source_id)
        if prediction is None:
            parser.error(f"No full prediction matches {call['call_id']}")
        packet_audio = packet_dir / str(call["audio_file"])
        if not packet_audio.is_file():
            parser.error(f"Packet audio is unavailable for {call['call_id']}")
        clipped = _clip_prediction(
            prediction,
            start=float(provenance["source_start"]),
            end=float(provenance["source_end"]),
            source_id=str(call["source_id"]),
            call_id=str(call["call_id"]),
            audio_profile=asdict(AudioInspector().inspect(packet_audio)),
        )
        if args.model:
            clipped["model"] = args.model
        word_count = sum(
            len(segment.get("words", []))
            for segment in clipped.get("transcript", {}).get("segments", [])
        )
        if word_count == 0:
            parser.error(f"{call['call_id']} has no timestamped words in its interval")
        destination = output_dir / f"{call['call_id']}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(clipped, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
        written += 1
        total_words += word_count

    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_count": len(predictions_by_source),
                "call_count": written,
                "word_count": total_words,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"calls": written, "words": total_words}))


if __name__ == "__main__":
    main()
