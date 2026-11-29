from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from azcall.diarization import SpeakerDiarizer
from azcall.evaluation import evaluate_diarization


ROLES = ("operator", "customer")


def _floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _overlap(left_start: float, left_end: float, right_start: float, right_end: float) -> float:
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))


def _speaker_mapping(turns: list[dict], gold: dict) -> dict[int, str]:
    speakers = sorted({int(turn["speaker"]) for turn in turns})
    if not speakers:
        return {}
    scores = {
        (speaker, role): sum(
            _overlap(
                float(turn["start"]),
                float(turn["end"]),
                float(segment["start"]),
                float(segment["end"]),
            )
            for turn in turns
            if int(turn["speaker"]) == speaker
            for segment in gold["segments"]
            if segment["role"] == role
        )
        for speaker in speakers
        for role in ROLES
    }
    if len(speakers) == 1:
        speaker = speakers[0]
        return {speaker: max(ROLES, key=lambda role: scores[(speaker, role)])}
    selected = speakers[:2]
    mapping = max(
        (
            {speaker: role for speaker, role in zip(selected, permutation)}
            for permutation in itertools.permutations(ROLES)
        ),
        key=lambda candidate: sum(
            scores[(speaker, role)] for speaker, role in candidate.items()
        ),
    )
    for speaker in speakers[2:]:
        mapping[speaker] = max(ROLES, key=lambda role: scores[(speaker, role)])
    return mapping


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return round(sum(values) / len(values), 4) if values else None


def _summary(rows: list[dict]) -> dict:
    return {
        "call_count": len(rows),
        "macro_mean_diarization_error_rate": _mean(rows, "diarization_error_rate"),
        "macro_mean_non_overlap_diarization_error_rate": _mean(
            rows, "non_overlap_diarization_error_rate"
        ),
        "macro_mean_overlap_recall": _mean(rows, "overlap_recall"),
        "macro_mean_missed_speech_rate": _mean(rows, "missed_speech_rate"),
        "macro_mean_false_alarm_rate": _mean(rows, "false_alarm_rate"),
        "macro_mean_speaker_confusion_rate": _mean(rows, "speaker_confusion_rate"),
        "mean_elapsed_sec": _mean(rows, "elapsed_sec"),
        "mean_turn_count": _mean(rows, "turn_count"),
        "mean_detected_overlap_sec": _mean(rows, "detected_overlap_sec"),
    }


def evaluate_config(
    *,
    packet: Path,
    manifest: dict,
    segmentation_model: Path,
    embedding_model: Path,
    window_shift_ratio: float,
    clustering_threshold: float,
    min_duration_on: float,
    min_duration_off: float,
    num_threads: int,
) -> dict:
    diarizer = SpeakerDiarizer(
        segmentation_model=segmentation_model,
        embedding_model=embedding_model,
        num_speakers=2,
        num_threads=num_threads,
        window_shift_ratio=window_shift_ratio,
        clustering_threshold=clustering_threshold,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
    )
    rows: list[dict] = []
    for call in manifest["calls"]:
        audio = packet / call["audio_file"]
        gold = json.loads((packet / call["gold_file"]).read_text(encoding="utf-8"))
        started = time.perf_counter()
        result = diarizer.process(audio)
        elapsed = time.perf_counter() - started
        turns = [
            {"start": turn.start, "end": turn.end, "speaker": turn.speaker}
            for turn in result.turns
        ]
        prediction = {
            "source_id": gold["source_id"],
            "role_mapping": _speaker_mapping(turns, gold),
            "diarization": {"turns": turns},
            "transcript": {"segments": []},
        }
        metrics = evaluate_diarization(
            prediction,
            gold,
            frame_sec=0.1,
            collar_sec=0.25,
        )
        rows.append(
            {
                "call_id": call["call_id"],
                "condition": call["condition"],
                **metrics,
                "elapsed_sec": round(elapsed, 4),
                "turn_count": len(turns),
                "detected_overlap_sec": result.overlap_duration_sec,
            }
        )
    conditions = {
        condition: _summary([row for row in rows if row["condition"] == condition])
        for condition in sorted({row["condition"] for row in rows})
    }
    return {
        "parameters": {
            "embedding_model": str(embedding_model),
            "window_shift_ratio": window_shift_ratio,
            "clustering_threshold": clustering_threshold,
            "min_duration_on": min_duration_on,
            "min_duration_off": min_duration_off,
        },
        **_summary(rows),
        "conditions": conditions,
        "calls": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--segmentation-model", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--window-shift-ratios", default="0.1")
    parser.add_argument("--clustering-thresholds", default="0.5")
    parser.add_argument("--min-durations-on", default="0.18")
    parser.add_argument("--min-durations-off", default="0.2")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    combinations = itertools.product(
        _floats(args.window_shift_ratios),
        _floats(args.clustering_thresholds),
        _floats(args.min_durations_on),
        _floats(args.min_durations_off),
    )
    results = []
    for window_shift_ratio, clustering_threshold, min_on, min_off in combinations:
        result = evaluate_config(
            packet=packet,
            manifest=manifest,
            segmentation_model=args.segmentation_model,
            embedding_model=args.embedding_model,
            window_shift_ratio=window_shift_ratio,
            clustering_threshold=clustering_threshold,
            min_duration_on=min_on,
            min_duration_off=min_off,
            num_threads=args.num_threads,
        )
        results.append(result)
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "calls"},
                ensure_ascii=False,
            ),
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "benchmark_type": manifest["benchmark_type"],
        "config_count": len(results),
        "promotion_allowed": False,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
