from __future__ import annotations

import argparse
import itertools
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


def _overlap_intervals(turns: list[dict]) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    for index, turn in enumerate(turns):
        for other in turns[index + 1 :]:
            if turn["speaker"] == other["speaker"]:
                continue
            start = max(turn["start"], other["start"])
            end = min(turn["end"], other["end"])
            if end > start:
                raw.append((start, end))
    merged: list[list[float]] = []
    for start, end in sorted(raw):
        if not merged or start > merged[-1][1] + 0.08:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(round(start, 3), round(end, 3)) for start, end in merged]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Postprocess one Sortformer inference over a bounded threshold sweep"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--onsets", type=float, nargs="+", default=[0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    )
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.35, 0.45, 0.55])
    parser.add_argument("--min-duration-ons", type=float, nargs="+", default=[0.0, 0.16])
    parser.add_argument("--min-duration-off", type=float, default=0.08)
    parser.add_argument("--max-speakers", type=int, default=4)
    args = parser.parse_args()

    import torch
    from omegaconf import OmegaConf
    from nemo.collections.asr.models import SortformerEncLabelModel
    from nemo.collections.asr.parts.utils.vad_utils import (
        PostProcessingParams,
        ts_vad_post_processing,
    )

    packet = args.packet.resolve()
    output_root = args.output_root.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = list(manifest.get("calls", []))
    audio_paths = [str(packet / call["audio_file"]) for call in calls]
    model = SortformerEncLabelModel.restore_from(
        restore_path=str(args.model.resolve()), map_location="cpu", strict=False
    )
    model.eval()
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300
    started = time.time()
    with torch.inference_mode():
        _segments, predictions = model.diarize(
            audio=audio_paths,
            batch_size=1,
            include_tensor_outputs=True,
            verbose=False,
        )
    inference_sec = time.time() - started

    configurations = [
        (onset, offset, min_on)
        for onset, offset, min_on in itertools.product(
            args.onsets, args.offsets, args.min_duration_ons
        )
        if offset <= onset
    ]
    config_rows: list[dict] = []
    for onset, offset, min_on in configurations:
        config_id = (
            f"spk{args.max_speakers}-on{onset:.2f}-off{offset:.2f}-minon{min_on:.2f}"
            f"-minoff{args.min_duration_off:.2f}"
        )
        destination = output_root / config_id
        params = OmegaConf.structured(PostProcessingParams())
        params.onset = onset
        params.offset = offset
        params.min_duration_on = min_on
        params.min_duration_off = args.min_duration_off
        overlap_counts: dict[str, int] = {}
        speaker_counts: dict[str, int] = {}
        for call, prediction in zip(calls, predictions):
            call_id = str(call["call_id"])
            matrix = prediction.squeeze(dim=0)
            turns: list[dict] = []
            ranked_speakers = sorted(
                range(matrix.shape[-1]),
                key=lambda speaker_id: float(matrix[:, speaker_id].sum()),
                reverse=True,
            )[: args.max_speakers]
            for speaker_id in sorted(ranked_speakers):
                timestamps = ts_vad_post_processing(
                    matrix[:, speaker_id],
                    cfg_vad_params=params,
                    unit_10ms_frame_count=8,
                    bypass_postprocessing=False,
                )
                turns.extend(
                    {
                        "start": round(float(start), 3),
                        "end": round(float(end), 3),
                        "speaker": f"speaker_{speaker_id}",
                    }
                    for start, end in timestamps.tolist()
                    if float(end) > float(start)
                )
            turns.sort(key=lambda turn: (turn["start"], turn["end"], turn["speaker"]))
            overlaps = _overlap_intervals(turns)
            row = {
                "schema_version": 1,
                "benchmark_type": "sortformer_postprocessing_candidate",
                "call_id": call_id,
                "source_id": call["source_id"],
                "provider": "local/nvidia-nemo",
                "model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
                "status": "completed",
                "audio_duration_sec": call.get("audio_duration_sec"),
                "configuration": {
                    "max_speakers": args.max_speakers,
                    "onset": onset,
                    "offset": offset,
                    "min_duration_on": min_on,
                    "min_duration_off": args.min_duration_off,
                },
                "diarization": {
                    "turns": turns,
                    "overlap_intervals": overlaps,
                    "speaker_count": len({turn["speaker"] for turn in turns}),
                    "strategy": "nvidia_streaming_sortformer_4spk_v2_1",
                },
            }
            _write(destination / f"{call_id}.json", row)
            speaker_counts[call_id] = row["diarization"]["speaker_count"]
            overlap_counts[call_id] = len(overlaps)
        summary = {
            "schema_version": 1,
            "config_id": config_id,
            "configuration": {
                "max_speakers": args.max_speakers,
                "onset": onset,
                "offset": offset,
                "min_duration_on": min_on,
                "min_duration_off": args.min_duration_off,
            },
            "speaker_counts": speaker_counts,
            "overlap_interval_counts": overlap_counts,
            "promotion_allowed": False,
        }
        _write(destination / "summary.json", summary)
        config_rows.append(summary)
        print(config_id, flush=True)

    sweep = {
        "schema_version": 1,
        "model": "nvidia/diar_streaming_sortformer_4spk-v2.1",
        "inference_sec": round(inference_sec, 3),
        "configuration_count": len(config_rows),
        "configurations": config_rows,
    }
    _write(output_root / "sweep.json", sweep)
    print(json.dumps({key: value for key, value in sweep.items() if key != "configurations"}))


if __name__ == "__main__":
    main()
