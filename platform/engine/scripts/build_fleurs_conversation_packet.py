from __future__ import annotations

import argparse
import csv
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from azcall.audio import load_pcm16_mono, resample_swr


TARGET_SAMPLE_RATE = 8000
SILENCE_SEC = 0.35
PARTIAL_OVERLAP_SEC = 1.75


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _rows(tsv: Path) -> dict[str, list[dict]]:
    by_gender = {"MALE": [], "FEMALE": []}
    used_text: dict[str, set[str]] = {"MALE": set(), "FEMALE": set()}
    with tsv.open("r", encoding="utf-8", newline="") as stream:
        for raw in csv.reader(stream, delimiter="\t"):
            if len(raw) < 7:
                continue
            gender = raw[6].strip().upper()
            normalized = raw[3].strip()
            duration = int(raw[5]) / 16000
            if (
                gender not in by_gender
                or normalized in used_text[gender]
                or not 4 <= duration <= 10
            ):
                continue
            used_text[gender].add(normalized)
            by_gender[gender].append(
                {
                    "audio_file": raw[1],
                    "text": raw[2].strip(),
                    "duration_sec": duration,
                    "gender": gender,
                }
            )
    for gender, rows in by_gender.items():
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"azcall-conversation-v1:{gender}:{row['audio_file']}".encode()
            ).hexdigest()
        )
    return by_gender


def _samples(path: Path) -> np.ndarray:
    samples, sample_rate = load_pcm16_mono(path)
    return resample_swr(samples.astype(np.float32), sample_rate, TARGET_SAMPLE_RATE)


def _write(path: Path, samples: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 32760:
        samples = samples * (32760 / peak)
    pcm16 = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(TARGET_SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())
    return len(pcm16) / TARGET_SAMPLE_RATE


def _sequential(turns: list[tuple[str, dict, np.ndarray]]) -> tuple[np.ndarray, list[dict]]:
    silence = np.zeros(round(SILENCE_SEC * TARGET_SAMPLE_RATE), dtype=np.float32)
    parts: list[np.ndarray] = []
    segments: list[dict] = []
    cursor = 0.0
    for index, (role, row, audio) in enumerate(turns):
        start = cursor
        end = start + len(audio) / TARGET_SAMPLE_RATE
        segments.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "role": role,
                "text": row["text"],
                "overlap": False,
                "unintelligible": False,
            }
        )
        parts.append(audio)
        cursor = end
        if index + 1 < len(turns):
            parts.append(silence)
            cursor += SILENCE_SEC
    return np.concatenate(parts), segments


def _overlapped(turns: list[tuple[str, dict, np.ndarray]]) -> tuple[np.ndarray, list[dict]]:
    pairs = (turns[:2], turns[2:])
    rendered: list[np.ndarray] = []
    segments: list[dict] = []
    cursor = 0.0
    for pair_index, pair in enumerate(pairs):
        pair_length = max(len(item[2]) for item in pair)
        mixed = np.zeros(pair_length, dtype=np.float32)
        for role, row, audio in pair:
            mixed[: len(audio)] += audio * 0.5
            segments.append(
                {
                    "start": round(cursor, 3),
                    "end": round(cursor + len(audio) / TARGET_SAMPLE_RATE, 3),
                    "role": role,
                    "text": row["text"],
                    "overlap": True,
                    "unintelligible": False,
                }
            )
        rendered.append(mixed)
        cursor += pair_length / TARGET_SAMPLE_RATE
        if pair_index == 0:
            rendered.append(
                np.zeros(round(SILENCE_SEC * TARGET_SAMPLE_RATE), dtype=np.float32)
            )
            cursor += SILENCE_SEC
    return np.concatenate(rendered), segments


def _rms_normalize(audio: np.ndarray, target_rms: float = 3500.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    return audio if rms <= 1e-6 else audio * (target_rms / rms)


def _partially_overlapped(
    turns: list[tuple[str, dict, np.ndarray]],
) -> tuple[np.ndarray, list[dict]]:
    normalized = [
        (role, row, _rms_normalize(audio)) for role, row, audio in turns
    ]
    starts: list[float] = [0.0]
    first_end = len(normalized[0][2]) / TARGET_SAMPLE_RATE
    starts.append(max(0.0, first_end - PARTIAL_OVERLAP_SEC))
    second_end = starts[1] + len(normalized[1][2]) / TARGET_SAMPLE_RATE
    starts.append(second_end + SILENCE_SEC)
    third_end = starts[2] + len(normalized[2][2]) / TARGET_SAMPLE_RATE
    starts.append(max(starts[2], third_end - PARTIAL_OVERLAP_SEC))
    duration = max(
        start + len(turn[2]) / TARGET_SAMPLE_RATE
        for start, turn in zip(starts, normalized)
    )
    mixed = np.zeros(round(duration * TARGET_SAMPLE_RATE), dtype=np.float32)
    segments: list[dict] = []
    for start, (role, row, audio) in zip(starts, normalized):
        start_sample = round(start * TARGET_SAMPLE_RATE)
        mixed[start_sample : start_sample + len(audio)] += audio * 0.5
        segments.append(
            {
                "start": round(start, 3),
                "end": round(start + len(audio) / TARGET_SAMPLE_RATE, 3),
                "role": role,
                "text": row["text"],
                "overlap": True,
                "unintelligible": False,
            }
        )
    segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    return mixed, segments


def build(
    *,
    tsv: Path,
    audio_dir: Path,
    output: Path,
    call_count: int = 6,
    split: str = "validation",
    layout: str = "mixed",
    start_index: int = 0,
) -> dict:
    if call_count < 2 or call_count % 2:
        raise ValueError("call_count must be an even number of at least two")
    if layout not in {"mixed", "partial_overlap"}:
        raise ValueError("layout must be 'mixed' or 'partial_overlap'")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    candidates = _rows(tsv)
    pool_offset = start_index * 2
    required = pool_offset + call_count * 2
    operator_pool = candidates["MALE"]
    customer_pool = candidates["FEMALE"]
    if len(customer_pool) < required:
        # The Azerbaijani validation split currently contains only male-labelled
        # recordings. Use disjoint deterministic cohorts to keep speaker sources
        # separate without pretending this benchmark covers gender diversity.
        operator_pool = candidates["MALE"][::2]
        customer_pool = candidates["MALE"][1::2]
    if len(operator_pool) < required or len(customer_pool) < required:
        raise ValueError("Not enough unique recordings for two speaker cohorts")
    output.mkdir(parents=True, exist_ok=True)
    calls: list[dict] = []
    for index in range(call_count):
        row_offset = pool_offset + index * 2
        operator_rows = operator_pool[row_offset : row_offset + 2]
        customer_rows = customer_pool[row_offset : row_offset + 2]
        rows = [
            operator_rows[0],
            customer_rows[0],
            operator_rows[1],
            customer_rows[1],
        ]
        turns = [
            (
                "operator" if turn_index % 2 == 0 else "customer",
                row,
                _samples(audio_dir / row["audio_file"]),
            )
            for turn_index, row in enumerate(rows)
        ]
        if layout == "partial_overlap":
            condition = "partial_overlap_interruptions"
            samples, segments = _partially_overlapped(turns)
        else:
            condition = "sequential" if index < call_count // 2 else "full_overlap_pairs"
            samples, segments = (
                _sequential(turns) if condition == "sequential" else _overlapped(turns)
            )
        call_id = f"conversation_{index + 1:02d}"
        audio_relative = Path("audio") / f"{call_id}.wav"
        duration = _write(output / audio_relative, samples)
        source_id = _source_id(output / audio_relative)
        gold_relative = Path("gold") / f"{call_id}.json"
        gold_path = output / gold_relative
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_id": source_id,
                    "annotator": "deterministic-fleurs-conversation-builder",
                    "segments": segments,
                    "source": {
                        "dataset": "google/fleurs",
                        "configuration": "az_az",
                        "split": split,
                        "license": "CC-BY-4.0",
                        "synthetic_condition": condition,
                        "original_audio_files": [row["audio_file"] for row in rows],
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": audio_relative.as_posix(),
                "audio_duration_sec": round(duration, 3),
                "gold_file": gold_relative.as_posix(),
                "condition": condition,
            }
        )
    manifest = {
        "schema_version": 1,
        "benchmark_type": "synthetic_two_speaker_azerbaijani_telephony",
        "private": False,
        "dataset": "google/fleurs",
        "configuration": "az_az",
        "split": split,
        "layout": layout,
        "start_index": start_index,
        "audio_transform": "8khz_mono_pcm16",
        "license": "CC-BY-4.0",
        "call_count": len(calls),
        "calls": calls,
    }
    (output / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--call-count", type=int, default=6)
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--layout", choices=("mixed", "partial_overlap"), default="mixed"
    )
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    manifest = build(
        tsv=args.tsv.resolve(),
        audio_dir=args.audio_dir.resolve(),
        output=args.output.resolve(),
        call_count=args.call_count,
        split=args.split,
        layout=args.layout,
        start_index=args.start_index,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
