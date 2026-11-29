from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rebind_predictions(
    *, source_packet: Path, processed_packet: Path, predictions: Path, output: Path
) -> dict:
    source_packet = source_packet.resolve()
    processed_packet = processed_packet.resolve()
    predictions = predictions.resolve()
    output = output.resolve()
    source_calls = {
        str(row["call_id"]): row
        for row in json.loads(
            (source_packet / "tasks.json").read_text(encoding="utf-8")
        )["calls"]
    }
    processed_calls = json.loads(
        (processed_packet / "tasks.json").read_text(encoding="utf-8")
    )["calls"]
    written: list[str] = []
    for processed_call in processed_calls:
        call_id = str(processed_call["call_id"])
        source_call = source_calls.get(call_id)
        if source_call is None:
            raise ValueError(f"Unknown source call: {call_id}")
        provenance = processed_call.get("preprocessing_provenance", {})
        source_id = str(source_call["source_id"])
        processed_source_id = str(processed_call["source_id"])
        if provenance.get("reference_source_id") != source_id:
            raise ValueError(f"Preprocessing reference source mismatch: {call_id}")
        processed_audio = processed_packet / str(processed_call["audio_file"])
        digest = _sha256(processed_audio)
        if (
            processed_source_id != digest[:16]
            or provenance.get("processed_audio_sha256") != digest
        ):
            raise ValueError(f"Preprocessed audio hash mismatch: {call_id}")
        prediction = json.loads(
            (predictions / f"{call_id}.json").read_text(encoding="utf-8")
        )
        if prediction.get("source_id") != processed_source_id:
            raise ValueError(f"Prediction processed source mismatch: {call_id}")
        if prediction.get("preprocessing_provenance") != provenance:
            raise ValueError(f"Prediction preprocessing provenance mismatch: {call_id}")
        rebound = copy.deepcopy(prediction)
        rebound["source_id"] = source_id
        rebound["evaluation_audio_binding"] = {
            "reference_source_id": source_id,
            "processed_source_id": processed_source_id,
            "processed_audio_sha256": digest,
            "transform": provenance.get("transform"),
            "text_only_rebinding": True,
            "gold_used": False,
        }
        _write(output / f"{call_id}.json", rebound)
        written.append(call_id)
    summary = {
        "schema_version": 1,
        "method": "source_verified_preprocessed_text_rebinding_v1",
        "call_count": len(written),
        "calls": sorted(written),
        "gold_used": False,
        "promotion_allowed": False,
    }
    _write(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebind source-verified preprocessed predictions for text evaluation"
    )
    parser.add_argument("--source-packet", type=Path, required=True)
    parser.add_argument("--processed-packet", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = rebind_predictions(
        source_packet=args.source_packet,
        processed_packet=args.processed_packet,
        predictions=args.predictions,
        output=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
