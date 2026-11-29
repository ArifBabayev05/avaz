"""Turn raw downloaded datasets into 16 kHz mono FLAC clips plus one manifest per source.

Runs on the data VM. Layout produced under --out:
    <source>/audio/<id>.flac
    <source>/manifest.jsonl   rows: {"audio": "<source>/audio/<id>.flac", "text", "source",
                                    "split", "duration"}
Audio paths are relative to --out so the tree can be copied anywhere (blob, NVMe).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import tarfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SAMPLE_RATE = 16000


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("i̇", "i").replace("̇", "")
    return " ".join(text.split())


def split_for(key: str, validation_percent: float) -> str:
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 10000
    return "validation" if bucket < validation_percent * 100 else "train"


def decode_with_ffmpeg(data: bytes | None = None, path: str | None = None) -> np.ndarray:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", path or "pipe:0",
               "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, input=data, capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.float32)


def to_16k(data: bytes) -> np.ndarray:
    try:
        samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        if rate == SAMPLE_RATE:
            return samples.mean(axis=1)
    except Exception:
        pass
    return decode_with_ffmpeg(data=data)


def write_clip(out: Path, relative: str, samples: np.ndarray) -> float:
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(samples, -1, 1), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return round(len(samples) / SAMPLE_RATE, 3)


# ---------------------------------------------------------------- LocalDoc
def _localdoc_shard(args: tuple[str, str]) -> list[dict]:
    shard, out_dir = args
    out = Path(out_dir)
    rows = []
    table = pq.read_table(shard, columns=["audio", "text"])
    for item in table.to_pylist():
        text = clean(item["text"])
        if not text or not item["audio"] or not item["audio"].get("bytes"):
            continue
        name = Path(item["audio"].get("path") or "").stem or hashlib.sha1(item["audio"]["bytes"]).hexdigest()
        clip_id = hashlib.sha1(f"{Path(shard).name}/{name}".encode()).hexdigest()[:16]
        try:
            samples = to_16k(item["audio"]["bytes"])
        except Exception:
            continue
        if not 0.5 <= len(samples) / SAMPLE_RATE <= 30:
            continue
        relative = f"localdoc-az-asr/audio/{clip_id[:2]}/{clip_id}.flac"
        duration = write_clip(out, relative, samples)
        rows.append({"audio": relative, "text": text, "source": "localdoc-az-asr",
                     "split": split_for(clip_id, 1.0), "duration": duration})
    return rows


def prepare_localdoc(raw: Path, out: Path, workers: int) -> list[dict]:
    shards = sorted(str(path) for path in (raw / "localdoc-az-asr" / "data").glob("*.parquet"))
    rows: list[dict] = []
    with ProcessPoolExecutor(workers) as pool:
        for index, shard_rows in enumerate(pool.map(_localdoc_shard, [(s, str(out)) for s in shards])):
            rows.extend(shard_rows)
            print(json.dumps({"localdoc_shards": index + 1, "of": len(shards), "rows": len(rows)}), flush=True)
    return rows


# ---------------------------------------------------------------- YODAS v3
def _yodas_words(transcript: str) -> list[tuple[float, str]]:
    words: list[tuple[float, str]] = []
    for segment in json.loads(transcript or "[]"):
        base = float(segment.get("start", 0)) / 1000
        for word in segment.get("words") or []:
            token = str(word.get("w", "")).strip()
            if token:
                words.append((base + float(word.get("t", 0)) / 1000, token))
    words.sort(key=lambda item: item[0])
    return words


def _yodas_video(args: tuple[str, str, str]) -> list[dict]:
    audio_path, transcript, out_dir = args
    out = Path(out_dir)
    video_id = Path(audio_path).name.split(".")[0]
    words = _yodas_words(transcript)
    if len(words) < 5:
        return []
    try:
        samples = decode_with_ffmpeg(path=audio_path)
    except Exception:
        return []
    split = split_for(video_id, 3.0)
    rows: list[dict] = []
    # Group words into <=20 s windows that break at pauses longer than 0.6 s.
    chunk: list[tuple[float, str]] = []
    for index, word in enumerate(words):
        next_start = words[index + 1][0] if index + 1 < len(words) else word[0] + 1.0
        chunk.append(word)
        span = next_start - chunk[0][0]
        if span >= 20 or (next_start - word[0] > 0.6 and span >= 4) or index + 1 == len(words):
            start = max(0.0, chunk[0][0] - 0.15)
            end = min(len(samples) / SAMPLE_RATE, next_start + 0.05)
            text = clean(" ".join(token for _, token in chunk))
            if 1.0 <= end - start <= 30 and len(text.split()) >= 2:
                clip = samples[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)]
                clip_id = f"{video_id}_{int(start * 1000):08d}"
                relative = f"yodas3-az/audio/{video_id[:2]}/{clip_id}.flac"
                duration = write_clip(out, relative, clip)
                rows.append({"audio": relative, "text": text, "source": "yodas3-az",
                             "split": split, "duration": duration})
            chunk = []
    return rows


def prepare_yodas(raw: Path, out: Path, workers: int) -> list[dict]:
    base = raw / "yodas3-az" / "data" / "az"
    extract = out / "_yodas_extract"
    extract.mkdir(parents=True, exist_ok=True)
    for tar in sorted((base / "audio").glob("*.tar")):
        with tarfile.open(tar) as archive:
            archive.extractall(extract, filter="data")
    files = {path.name.split(".")[0]: str(path) for path in extract.rglob("*") if path.is_file()}
    jobs = []
    for meta in sorted((base / "metadata").glob("*.parquet")):
        for item in pq.read_table(meta, columns=["id", "transcript"]).to_pylist():
            if item["id"] in files:
                jobs.append((files[item["id"]], item["transcript"], str(out)))
    rows: list[dict] = []
    with ProcessPoolExecutor(workers) as pool:
        for video_rows in pool.map(_yodas_video, jobs, chunksize=4):
            rows.extend(video_rows)
    print(json.dumps({"yodas_videos": len(jobs), "rows": len(rows)}), flush=True)
    return rows


# ---------------------------------------------------------------- FLEURS
def prepare_fleurs(raw: Path, out: Path, name: str) -> list[dict]:
    base = raw / name / "data" / "az_az"
    rows: list[dict] = []
    # FLEURS test stays out of training: it is a public benchmark we report on.
    for split_name, split in (("train", "train"), ("dev", "validation")):
        tsv = base / f"{split_name}.tsv"
        archive_path = base / "audio" / f"{split_name}.tar.gz"
        if not tsv.is_file() or not archive_path.is_file():
            continue
        texts = {}
        with tsv.open(encoding="utf-8") as handle:
            for record in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(record) > 2:
                    texts[record[1]] = clean(record[2])
        with tarfile.open(archive_path) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                file_name = Path(member.name).name
                text = texts.get(file_name)
                if not text:
                    continue
                samples = to_16k(archive.extractfile(member).read())
                relative = f"{name}/audio/{split_name}/{Path(file_name).stem}.flac"
                duration = write_clip(out, relative, samples)
                rows.append({"audio": relative, "text": text, "source": name,
                             "split": split, "duration": duration})
    print(json.dumps({name: len(rows)}), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", action="append", required=True,
                        choices=["localdoc-az-asr", "yodas3-az", "fleurs-az", "fleurs-r-az"])
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    for source in args.source:
        if source == "localdoc-az-asr":
            rows = prepare_localdoc(raw, out, args.workers)
        elif source == "yodas3-az":
            rows = prepare_yodas(raw, out, args.workers)
        else:
            rows = prepare_fleurs(raw, out, source)
        manifest = out / source / "manifest.jsonl"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        hours = sum(r["duration"] for r in rows) / 3600
        print(json.dumps({"source": source, "rows": len(rows), "hours": round(hours, 2)}), flush=True)


if __name__ == "__main__":
    main()
