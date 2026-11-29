from __future__ import annotations

import argparse
import csv
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from azcall.audio import load_pcm16_mono, resample_swr
from azcall.fleurs_training_data import (
    FLEURS_LICENSE,
    FLEURS_REPOSITORY,
    FLEURS_REVISION,
)


TARGET_SAMPLE_RATE = 8000
DEFAULT_BUCKET_COUNTS = {"short": 6, "medium": 10, "long": 8}


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bucket(duration_sec: float) -> str:
    if duration_sec < 6:
        return "short"
    if duration_sec < 10:
        return "medium"
    return "long"


def _rows(tsv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for raw in reader:
            if len(raw) < 6:
                raise ValueError("FLEURS TSV row has fewer than six columns")
            # A small number of official FLEURS rows omit the optional raw
            # transcription column. Duration and gender remain the final two
            # fields in both the six- and seven-column forms.
            duration_sec = int(raw[-2]) / 16000
            rows.append(
                {
                    "sentence_id": raw[0],
                    "audio_file": raw[1],
                    "text": raw[2].strip(),
                    "normalized_text": raw[3].strip(),
                    "duration_sec": duration_sec,
                    "gender": raw[-1].strip(),
                    "bucket": _bucket(duration_sec),
                }
            )
    return rows


def select_rows(rows: list[dict], bucket_counts: dict[str, int]) -> list[dict]:
    selected: list[dict] = []
    used_text: set[str] = set()
    for bucket, count in bucket_counts.items():
        candidates = sorted(
            (row for row in rows if row["bucket"] == bucket),
            key=lambda row: hashlib.sha256(
                f"azcall-fleurs-v1:{row['audio_file']}".encode()
            ).hexdigest(),
        )
        for row in candidates:
            normalized = row["normalized_text"]
            if normalized in used_text:
                continue
            selected.append(row)
            used_text.add(normalized)
            if sum(item["bucket"] == bucket for item in selected) == count:
                break
        actual = sum(item["bucket"] == bucket for item in selected)
        if actual != count:
            raise ValueError(
                f"FLEURS bucket {bucket} has only {actual} unique rows; expected {count}"
            )
    return selected


def write_telephony_wav(source: Path, destination: Path) -> float:
    samples, sample_rate = load_pcm16_mono(source)
    signal = resample_swr(samples.astype(np.float32), sample_rate, TARGET_SAMPLE_RATE)
    pcm16 = np.clip(np.rint(signal), -32768, 32767).astype("<i2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(TARGET_SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())
    return len(pcm16) / TARGET_SAMPLE_RATE


def build_packet(
    *,
    tsv: Path,
    audio_dir: Path,
    output: Path,
    split: str = "validation",
) -> dict:
    if not split.strip():
        raise ValueError("split cannot be empty")
    selected = select_rows(_rows(tsv), DEFAULT_BUCKET_COUNTS)
    calls: list[dict] = []
    output.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(selected, start=1):
        call_id = f"fleurs_{index:02d}"
        source = audio_dir / row["audio_file"]
        if not source.is_file():
            raise FileNotFoundError(source)
        audio_relative = Path("audio") / f"{call_id}.wav"
        audio_path = output / audio_relative
        duration_sec = write_telephony_wav(source, audio_path)
        source_id = _source_id(audio_path)
        gold_relative = Path("gold") / f"{call_id}.json"
        gold_path = output / gold_relative
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold = {
            "schema_version": 1,
            "source_id": source_id,
            "annotator": "google-fleurs-human-reference",
            "segments": [
                {
                    "start": 0.0,
                    "end": round(duration_sec, 3),
                    "role": "customer",
                    "text": row["text"],
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
            "source": {
                "dataset": FLEURS_REPOSITORY,
                "configuration": "az_az",
                "split": split,
                "revision": FLEURS_REVISION,
                "sentence_id": row["sentence_id"],
                "original_audio_file": row["audio_file"],
                "license": FLEURS_LICENSE,
            },
        }
        gold_path.write_text(
            json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": audio_relative.as_posix(),
                "audio_duration_sec": round(duration_sec, 3),
                "gold_file": gold_relative.as_posix(),
                "duration_bucket": row["bucket"],
            }
        )

    manifest = {
        "schema_version": 1,
        "benchmark_type": "public_human_gold_stt",
        "private": False,
        "dataset": FLEURS_REPOSITORY,
        "dataset_revision": FLEURS_REVISION,
        "configuration": "az_az",
        "source_split": split,
        "source_tsv_sha256": _sha256(tsv),
        "selection_strategy": "azcall-fleurs-sha256-duration-buckets-v1",
        "audio_transform": "8khz_mono_pcm16",
        "license": FLEURS_LICENSE,
        "call_count": len(calls),
        "calls": calls,
    }
    (output / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic 8 kHz Azerbaijani FLEURS gold packet"
    )
    parser.add_argument("--tsv", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()
    manifest = build_packet(
        tsv=Path(args.tsv).resolve(),
        audio_dir=Path(args.audio_dir).resolve(),
        output=Path(args.output).resolve(),
        split=args.split,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
