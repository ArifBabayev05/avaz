from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _parse_turn(raw: str) -> dict:
    start, end, speaker = str(raw).split(maxsplit=2)
    return {
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "speaker": speaker,
    }


def _overlap_intervals(turns: list[dict]) -> list[tuple[float, float]]:
    overlaps: list[tuple[float, float]] = []
    for index, turn in enumerate(turns):
        for other in turns[index + 1 :]:
            if other["speaker"] == turn["speaker"]:
                continue
            start = max(turn["start"], other["start"])
            end = min(turn["end"], other["end"])
            if end > start:
                overlaps.append((start, end))
    merged: list[list[float]] = []
    for start, end in sorted(overlaps):
        if not merged or start > merged[-1][1] + 0.08:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(round(start, 3), round(end, 3)) for start, end in merged]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NVIDIA Streaming Sortformer as an isolated diarization candidate"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    packet = args.packet.resolve()
    output = args.output_dir.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = list(manifest.get("calls", []))
    audio_paths = [str(packet / call["audio_file"]) for call in calls]

    loaded_at = time.time()
    model = SortformerEncLabelModel.restore_from(
        restore_path=str(args.model.resolve()), map_location="cpu", strict=False
    )
    model.eval()
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300
    load_sec = time.time() - loaded_at

    inferred_at = time.time()
    with torch.inference_mode():
        raw_results = model.diarize(audio=audio_paths, batch_size=1)
    inference_sec = time.time() - inferred_at
    if len(raw_results) != len(calls):
        raise RuntimeError("Sortformer returned a different number of results")

    rows: list[dict] = []
    for call, raw_turns in zip(calls, raw_results):
        call_id = str(call["call_id"])
        turns = sorted(
            (_parse_turn(raw) for raw in raw_turns),
            key=lambda turn: (turn["start"], turn["end"], turn["speaker"]),
        )
        overlaps = _overlap_intervals(turns)
        row = {
            "schema_version": 1,
            "benchmark_type": "sortformer_diarization_candidate",
            "call_id": call_id,
            "source_id": call["source_id"],
            "provider": "local/nvidia-nemo",
            "model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
            "status": "completed",
            "audio_duration_sec": call.get("audio_duration_sec"),
            "diarization": {
                "turns": turns,
                "overlap_intervals": overlaps,
                "speaker_count": len({turn["speaker"] for turn in turns}),
                "strategy": "nvidia_streaming_sortformer_4spk_v2_1",
            },
            "capabilities": {
                "word_timestamps_returned": False,
                "speaker_labels_returned": True,
                "overlap_detection_returned": True,
            },
        }
        _write(output / f"{call_id}.json", row)
        rows.append(row)
        print(
            f"{call_id}: speakers={row['diarization']['speaker_count']} "
            f"turns={len(turns)} overlaps={len(overlaps)}",
            flush=True,
        )

    total_audio = sum(float(call.get("audio_duration_sec") or 0) for call in calls)
    summary = {
        "schema_version": 1,
        "provider": "local/nvidia-nemo",
        "model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
        "clip_count": len(rows),
        "audio_duration_sec": round(total_audio, 3),
        "model_load_sec": round(load_sec, 3),
        "inference_sec": round(inference_sec, 3),
        "real_time_factor": round(inference_sec / max(total_audio, 1e-9), 4),
        "speaker_counts": {
            row["call_id"]: row["diarization"]["speaker_count"] for row in rows
        },
        "overlap_interval_counts": {
            row["call_id"]: len(row["diarization"]["overlap_intervals"])
            for row in rows
        },
    }
    _write(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
