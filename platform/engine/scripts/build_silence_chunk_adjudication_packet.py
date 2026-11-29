from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from azcall.annotation_packet import _clip_prediction
from azcall.audio import decode_audio
from azcall.chunked_stt import plan_audio_chunks, write_audio_chunk
from azcall.gemini_transcribe import content_id
from azcall.prediction_set_validation import read_source_verified_json


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Gold-free silence-bounded audio adjudication chunks"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate", action="append", type=_named_directory, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-sec", type=float, default=8.0)
    parser.add_argument("--boundary-search-sec", type=float, default=1.25)
    parser.add_argument("--min-tail-sec", type=float, default=2.0)
    parser.add_argument("--call", action="append", default=[])
    args = parser.parse_args()
    candidates = dict(args.candidate)
    if len(candidates) != len(args.candidate):
        raise ValueError("Candidate labels must be unique")

    packet = args.packet.resolve()
    output = args.output_dir.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls", [])
    requested = set(args.call)
    known = {str(call["call_id"]) for call in calls}
    if requested - known:
        raise ValueError(f"Unknown calls: {sorted(requested - known)}")
    if requested:
        calls = [call for call in calls if str(call["call_id"]) in requested]

    chunk_calls = []
    for call in calls:
        original_call_id = str(call["call_id"])
        original_source_id = str(call["source_id"])
        audio = packet / str(call["audio_file"])
        decoded = decode_audio(audio)
        plans = plan_audio_chunks(
            decoded,
            target_sec=args.target_sec,
            overlap_sec=0.0,
            boundary_search_sec=args.boundary_search_sec,
            min_tail_sec=args.min_tail_sec,
        )
        source_predictions = {
            name: read_source_verified_json(
                directory / f"{original_call_id}.json",
                expected_source_id=original_source_id,
                artifact=f"Chunk candidate {name}",
            )
            for name, directory in candidates.items()
        }
        for plan in plans:
            chunk_id = f"{original_call_id}_chunk{plan.index + 1:02d}"
            relative_audio = Path("audio") / f"{chunk_id}.wav"
            chunk_audio = write_audio_chunk(decoded, plan, output / relative_audio)
            chunk_source_id = content_id(chunk_audio)
            prediction_files = {}
            for name, prediction in source_predictions.items():
                clipped = _clip_prediction(
                    prediction,
                    start=plan.start_sec,
                    end=plan.end_sec,
                    source_id=chunk_source_id,
                    call_id=chunk_id,
                )
                if not clipped.get("transcript", {}).get("text", "").strip():
                    raise ValueError(
                        f"Chunk {chunk_id} has no timestamped candidate text for {name}"
                    )
                relative_prediction = Path("predictions") / name / f"{chunk_id}.json"
                _write(output / relative_prediction, clipped)
                prediction_files[name] = relative_prediction.as_posix()
            chunk_calls.append(
                {
                    "call_id": chunk_id,
                    "source_id": chunk_source_id,
                    "audio_file": relative_audio.as_posix(),
                    "audio_duration_sec": round(plan.duration_sec, 3),
                    "prediction_files": prediction_files,
                    "chunk_provenance": {
                        "original_call_id": original_call_id,
                        "original_source_id": original_source_id,
                        "start_sec": plan.start_sec,
                        "end_sec": plan.end_sec,
                        "strategy": "silence_bounded_nonoverlap_v1",
                    },
                }
            )
    _write(
        output / "tasks.json",
        {
            "schema_version": 1,
            "private": True,
            "contains_audio": True,
            "selection": {
                "strategy": "silence_bounded_nonoverlap_v1",
                "target_sec": args.target_sec,
                "boundary_search_sec": args.boundary_search_sec,
                "min_tail_sec": args.min_tail_sec,
                "gold_used": False,
            },
            "candidate_labels": list(candidates),
            "call_count": len(chunk_calls),
            "calls": chunk_calls,
        },
    )
    print(json.dumps({"output": str(output), "chunk_count": len(chunk_calls)}, indent=2))


if __name__ == "__main__":
    main()

