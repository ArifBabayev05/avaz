from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from azcall.audio import load_pcm16_mono, resample_linear
from azcall.diarization import (
    PyannoteOverlapDetector,
    interval_duration,
    merge_intervals,
)


def _intersection(start: float, end: float, left: float, right: float) -> float:
    return max(0.0, min(end, right) - max(start, left))


def augment(
    prediction: dict,
    *,
    audio: Path,
    detector: PyannoteOverlapDetector,
) -> dict:
    result = copy.deepcopy(prediction)
    pcm16, sample_rate = load_pcm16_mono(audio)
    signal = pcm16.astype(np.float32) / 32768.0
    if sample_rate != detector.sample_rate:
        signal = resample_linear(signal, sample_rate, detector.sample_rate).astype(
            np.float32
        )
    additional = detector.process(signal)
    existing = [
        (float(interval[0]), float(interval[1]))
        for interval in result.get("diarization", {}).get("overlap_intervals", [])
    ]
    intervals = merge_intervals([*existing, *additional])
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            duration = max(0.01, end - start)
            is_overlap = any(
                _intersection(start, end, left, right) >= min(0.04, duration / 2)
                for left, right in intervals
            )
            if is_overlap:
                word["overlap"] = True
                word["speaker"] = None
                word["role"] = "unknown"
                word["speaker_confidence"] = 0.0
                word["attribution"] = "ambiguous_overlap"
        segment["overlap"] = any(
            bool(word.get("overlap")) for word in segment.get("words", [])
        )
    diarization = result.setdefault("diarization", {})
    diarization["overlap_intervals"] = intervals
    diarization["overlap_duration_sec"] = round(interval_duration(intervals), 3)
    diarization["strategy"] = "model+probabilistic_overlap"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--segmentation-model", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--min-duration-on", type=float, default=0.18)
    parser.add_argument("--min-duration-off", type=float, default=0.20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calls", nargs="+")
    args = parser.parse_args()

    packet = args.packet.resolve()
    predictions = args.predictions.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    selected_calls = set(args.calls) if args.calls else None
    detector = PyannoteOverlapDetector(
        args.segmentation_model.resolve(),
        probability_threshold=args.threshold,
        min_duration_on=args.min_duration_on,
        min_duration_off=args.min_duration_off,
    )
    for call in manifest["calls"]:
        call_id = str(call["call_id"])
        if selected_calls is not None and call_id not in selected_calls:
            continue
        prediction = json.loads(
            (predictions / f"{call_id}.json").read_text(encoding="utf-8")
        )
        augmented = augment(
            prediction,
            audio=packet / call["audio_file"],
            detector=detector,
        )
        (output / f"{call_id}.json").write_text(
            json.dumps(augmented, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    processed = (
        len(selected_calls)
        if selected_calls is not None
        else len(manifest["calls"])
    )
    print(json.dumps({"calls": processed, "output": str(output)}))


if __name__ == "__main__":
    main()
