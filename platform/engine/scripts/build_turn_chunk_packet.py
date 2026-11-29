from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from azcall.audio import decode_audio
from azcall.chunked_stt import AudioChunk, write_audio_chunk
from azcall.gemini_transcribe import content_id
from azcall.prediction_set_validation import read_source_verified_json


STRATEGY_VERSION = "anchor-turn-bounded-nonoverlap-v1"


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _speech_segments(prediction: dict, *, duration_sec: float) -> list[dict]:
    rows: list[dict] = []
    for raw in prediction.get("transcript", {}).get("segments", []):
        try:
            start = max(0.0, min(duration_sec, float(raw["start"])))
            end = max(0.0, min(duration_sec, float(raw["end"])))
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start or not str(raw.get("text", "")).strip():
            continue
        role = str(raw.get("role", "unknown")).strip().lower()
        if role not in {"operator", "customer", "system", "unknown"}:
            role = "unknown"
        rows.append({"start": start, "end": end, "role": role})
    return sorted(rows, key=lambda row: (row["start"], row["end"]))


def plan_turn_chunks(
    segments: list[dict], *, duration_sec: float, overlap_epsilon_sec: float = 0.02
) -> list[dict]:
    if duration_sec <= 0:
        raise ValueError("Audio duration must be positive")
    if overlap_epsilon_sec < 0:
        raise ValueError("Overlap epsilon cannot be negative")
    if not segments:
        return [
            {
                "start_sec": 0.0,
                "end_sec": round(duration_sec, 3),
                "roles": ["unknown"],
                "anchor_segment_count": 0,
            }
        ]

    groups: list[dict] = []
    for segment in segments:
        if (
            groups
            and float(segment["start"])
            < float(groups[-1]["speech_end"]) - overlap_epsilon_sec
        ):
            groups[-1]["speech_end"] = max(
                float(groups[-1]["speech_end"]), float(segment["end"])
            )
            groups[-1]["roles"].add(str(segment["role"]))
            groups[-1]["anchor_segment_count"] += 1
        else:
            groups.append(
                {
                    "speech_start": float(segment["start"]),
                    "speech_end": float(segment["end"]),
                    "roles": {str(segment["role"])},
                    "anchor_segment_count": 1,
                }
            )

    boundaries = [0.0]
    for left, right in zip(groups, groups[1:]):
        gap_boundary = (
            float(left["speech_end"]) + float(right["speech_start"])
        ) / 2.0
        boundaries.append(max(boundaries[-1], min(duration_sec, gap_boundary)))
    boundaries.append(duration_sec)

    chunks: list[dict] = []
    for index, group in enumerate(groups):
        start = boundaries[index]
        end = boundaries[index + 1]
        if end <= start:
            raise ValueError("Turn chunk planner produced an empty interval")
        chunks.append(
            {
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "roles": sorted(group["roles"]),
                "anchor_segment_count": int(group["anchor_segment_count"]),
            }
        )
    return chunks


def build_packet(
    *,
    packet: Path,
    anchor_dir: Path,
    output: Path,
    requested_calls: set[str] | None = None,
) -> dict:
    packet = packet.resolve()
    anchor_dir = anchor_dir.resolve()
    output = output.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls", [])
    known = {str(call["call_id"]) for call in calls}
    selected = set(requested_calls or ())
    if selected - known:
        raise ValueError(f"Unknown packet calls: {sorted(selected - known)}")
    if selected:
        calls = [call for call in calls if str(call["call_id"]) in selected]
    if not calls:
        raise ValueError("No calls selected")

    chunk_calls: list[dict] = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        audio_path = (packet / str(call["audio_file"])).resolve()
        if content_id(audio_path) != source_id:
            raise ValueError(f"Packet source_id mismatch: {call_id}")
        duration = float(call.get("audio_duration_sec") or 0.0)
        anchor = read_source_verified_json(
            anchor_dir / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Turn chunk anchor",
        )
        segments = _speech_segments(anchor, duration_sec=duration)
        plans = plan_turn_chunks(segments, duration_sec=duration)
        decoded = decode_audio(audio_path)
        for index, plan in enumerate(plans, start=1):
            chunk_id = f"{call_id}_turn{index:02d}"
            relative_audio = Path("audio") / f"{chunk_id}.wav"
            rendered = write_audio_chunk(
                decoded,
                AudioChunk(
                    index=index - 1,
                    start_sec=float(plan["start_sec"]),
                    end_sec=float(plan["end_sec"]),
                ),
                output / relative_audio,
            )
            chunk_source_id = content_id(rendered)
            chunk_calls.append(
                {
                    "call_id": chunk_id,
                    "source_id": chunk_source_id,
                    "audio_file": relative_audio.as_posix(),
                    "audio_duration_sec": round(
                        float(plan["end_sec"]) - float(plan["start_sec"]), 3
                    ),
                    "preprocessing_provenance": {
                        "strategy": STRATEGY_VERSION,
                        "reference_source_id": source_id,
                        "original_call_id": call_id,
                        "start_sec": plan["start_sec"],
                        "end_sec": plan["end_sec"],
                        "anchor_roles": plan["roles"],
                        "anchor_segment_count": plan["anchor_segment_count"],
                        "gold_used": False,
                    },
                }
            )

    result = {
        "schema_version": 1,
        "private": True,
        "contains_audio": True,
        "contains_transcript_pii": False,
        "selection": {
            "strategy": STRATEGY_VERSION,
            "anchor_directory": str(anchor_dir),
            "gold_used": False,
        },
        "call_count": len(chunk_calls),
        "calls": chunk_calls,
    }
    _write(output / "tasks.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build non-overlapping audio chunks from Gold-free anchor turns"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--call", action="append", default=[])
    args = parser.parse_args()
    result = build_packet(
        packet=args.packet,
        anchor_dir=args.anchor_dir,
        output=args.output_dir,
        requested_calls=set(args.call) if args.call else None,
    )
    print(
        json.dumps(
            {"output": str(args.output_dir.resolve()), "chunk_count": result["call_count"]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
