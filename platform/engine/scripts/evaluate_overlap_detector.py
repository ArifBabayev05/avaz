from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from azcall.audio import load_pcm16_mono, resample_linear


POWERSET_CARDINALITY = np.asarray([0, 1, 1, 1, 2, 2, 2], dtype=np.float32)


def _floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _smooth(mask: np.ndarray, frame_sec: float, min_on: float, min_off: float) -> np.ndarray:
    result = mask.astype(bool).copy()
    max_gap = max(0, int(round(min_off / frame_sec)))
    if max_gap:
        index = 0
        while index < len(result):
            if result[index]:
                index += 1
                continue
            start = index
            while index < len(result) and not result[index]:
                index += 1
            if start > 0 and index < len(result) and index - start <= max_gap:
                result[start:index] = True
    min_run = max(1, int(math.ceil(min_on / frame_sec)))
    index = 0
    while index < len(result):
        if not result[index]:
            index += 1
            continue
        start = index
        while index < len(result) and result[index]:
            index += 1
        if index - start < min_run:
            result[start:index] = False
    return result


class RawPyannoteOverlapDetector:
    def __init__(self, model: Path, window_shift_ratio: float = 0.1) -> None:
        self.session = ort.InferenceSession(
            str(model), providers=["CPUExecutionProvider"]
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.sample_rate = int(metadata["sample_rate"])
        self.window_size = int(metadata["window_size"])
        self.receptive_field_shift = int(metadata["receptive_field_shift"])
        self.receptive_field_size = int(metadata["receptive_field_size"])
        self.window_shift = max(1, int(self.window_size * window_shift_ratio))
        self.input_name = self.session.get_inputs()[0].name

    @property
    def frame_sec(self) -> float:
        return self.receptive_field_shift / self.sample_rate

    def scores(self, path: Path) -> tuple[np.ndarray, np.ndarray, float]:
        pcm16, source_rate = load_pcm16_mono(path)
        audio = pcm16.astype(np.float32) / 32768.0
        if source_rate != self.sample_rate:
            audio = resample_linear(audio, source_rate, self.sample_rate).astype(
                np.float32
            )
        sample_count = len(audio)
        if sample_count <= self.window_size:
            starts = [0]
        else:
            full = (sample_count - self.window_size) // self.window_shift + 1
            starts = [index * self.window_shift for index in range(full)]
            if (sample_count - self.window_size) % self.window_shift:
                starts.append(full * self.window_shift)

        cardinality_sum: np.ndarray | None = None
        overlap_probability_sum: np.ndarray | None = None
        weights: np.ndarray | None = None
        for start_sample in starts:
            chunk = np.zeros(self.window_size, dtype=np.float32)
            available = max(0, min(self.window_size, sample_count - start_sample))
            if available:
                chunk[:available] = audio[start_sample : start_sample + available]
            logits = self.session.run(
                None, {self.input_name: chunk.reshape(1, 1, -1)}
            )[0][0]
            probabilities = _softmax(logits)
            hard_cardinality = POWERSET_CARDINALITY[np.argmax(logits, axis=-1)]
            soft_overlap = probabilities[:, 4:].sum(axis=-1)
            start_frame = int(start_sample / self.receptive_field_shift + 0.5)
            stop_frame = start_frame + len(hard_cardinality)
            if cardinality_sum is None:
                expected_frames = (
                    self.window_size + (len(starts) - 1) * self.window_shift
                ) // self.receptive_field_shift + 1
                cardinality_sum = np.zeros(expected_frames, dtype=np.float32)
                overlap_probability_sum = np.zeros(expected_frames, dtype=np.float32)
                weights = np.zeros(expected_frames, dtype=np.float32)
            assert overlap_probability_sum is not None and weights is not None
            stop_frame = min(stop_frame, len(cardinality_sum))
            usable = stop_frame - start_frame
            cardinality_sum[start_frame:stop_frame] += hard_cardinality[:usable]
            overlap_probability_sum[start_frame:stop_frame] += soft_overlap[:usable]
            weights[start_frame:stop_frame] += 1.0

        assert cardinality_sum is not None
        assert overlap_probability_sum is not None
        assert weights is not None
        keep = min(len(weights), sample_count // self.receptive_field_shift + 1)
        denominator = np.maximum(weights[:keep], 1e-12)
        hard_count = np.floor(cardinality_sum[:keep] / denominator + 0.5)
        soft_overlap = overlap_probability_sum[:keep] / denominator
        return hard_count, soft_overlap, sample_count / self.sample_rate


def _gold_overlap(gold: dict, frame_sec: float, duration: float) -> np.ndarray:
    frame_count = max(1, int(math.ceil(duration / frame_sec)))
    counts = np.zeros(frame_count, dtype=np.int16)
    centers = (np.arange(frame_count) + 0.5) * frame_sec
    for segment in gold["segments"]:
        counts += (
            (centers >= float(segment["start"]))
            & (centers < float(segment["end"]))
        ).astype(np.int16)
    return counts > 1


def _score(predicted: np.ndarray, gold: np.ndarray, frame_sec: float) -> dict:
    usable = min(len(predicted), len(gold))
    predicted = predicted[:usable]
    gold = gold[:usable]
    tp = int(np.sum(predicted & gold))
    fp = int(np.sum(predicted & ~gold))
    fn = int(np.sum(~predicted & gold))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "true_positive_sec": round(tp * frame_sec, 3),
        "false_positive_sec": round(fp * frame_sec, 3),
        "false_negative_sec": round(fn * frame_sec, 3),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--segmentation-model", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--min-duration-on", type=float, default=0.18)
    parser.add_argument("--min-duration-off", type=float, default=0.2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    detector = RawPyannoteOverlapDetector(args.segmentation_model.resolve())
    thresholds: list[float | str] = ["official_hard", *_floats(args.thresholds)]
    rows = []
    for call in manifest["calls"]:
        condition = call.get("condition", "single_speaker")
        gold = json.loads((packet / call["gold_file"]).read_text(encoding="utf-8"))
        started = time.perf_counter()
        hard_count, soft_overlap, duration = detector.scores(
            packet / call["audio_file"]
        )
        elapsed = time.perf_counter() - started
        gold_mask = _gold_overlap(gold, detector.frame_sec, duration)
        for threshold in thresholds:
            raw = hard_count >= 2 if threshold == "official_hard" else soft_overlap >= threshold
            predicted = _smooth(
                raw,
                detector.frame_sec,
                args.min_duration_on,
                args.min_duration_off,
            )
            rows.append(
                {
                    "call_id": call["call_id"],
                    "condition": condition,
                    "threshold": threshold,
                    "elapsed_sec": round(elapsed, 4),
                    **_score(predicted, gold_mask, detector.frame_sec),
                }
            )

    summaries = []
    for threshold in thresholds:
        selected = [row for row in rows if row["threshold"] == threshold]
        for condition in ("all", *sorted({row["condition"] for row in selected})):
            condition_rows = (
                selected
                if condition == "all"
                else [row for row in selected if row["condition"] == condition]
            )
            tp = sum(row["true_positive_sec"] for row in condition_rows)
            fp = sum(row["false_positive_sec"] for row in condition_rows)
            fn = sum(row["false_negative_sec"] for row in condition_rows)
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn) if tp + fn else None
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision is not None
                and recall is not None
                and precision + recall
                else None
            )
            summaries.append(
                {
                    "threshold": threshold,
                    "condition": condition,
                    "precision": round(precision, 4) if precision is not None else None,
                    "recall": round(recall, 4) if recall is not None else None,
                    "f1": round(f1, 4) if f1 is not None else None,
                    "true_positive_sec": round(tp, 3),
                    "false_positive_sec": round(fp, 3),
                    "false_negative_sec": round(fn, 3),
                }
            )
    payload = {
        "schema_version": 1,
        "benchmark_type": manifest["benchmark_type"],
        "frame_sec": detector.frame_sec,
        "min_duration_on": args.min_duration_on,
        "min_duration_off": args.min_duration_off,
        "promotion_allowed": False,
        "summaries": summaries,
        "calls": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
