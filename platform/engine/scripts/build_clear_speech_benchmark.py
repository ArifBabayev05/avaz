from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

from azcall.evaluation import evaluation_words


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _crop_wav(source: Path, destination: Path, start: float, end: float) -> float:
    with wave.open(str(source), "rb") as reader:
        if reader.getcomptype() != "NONE":
            raise ValueError(f"Benchmark source must be uncompressed PCM: {source}")
        sample_rate = reader.getframerate()
        frame_count = reader.getnframes()
        first = max(0, min(frame_count, round(start * sample_rate)))
        stop = max(first + 1, min(frame_count, round(end * sample_rate)))
        reader.setpos(first)
        frames = reader.readframes(stop - first)
        params = reader.getparams()
    with wave.open(str(destination), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(frames)
    return (stop - first) / sample_rate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a private benchmark of intelligible non-overlap Gold segments"
    )
    parser.add_argument("packet")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    output = Path(args.output).resolve()
    audio_root = output / "audio"
    reference_root = output / "references"
    audio_root.mkdir(parents=True, exist_ok=True)
    reference_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    rows: list[dict] = []
    total_duration = 0.0
    total_words = 0

    for source_call in manifest.get("calls", []):
        source_call_id = str(source_call["call_id"])
        source_audio = (packet / source_call["audio_file"]).resolve()
        gold_path = gold_root / f"{source_call_id}.json"
        if not source_audio.is_file() or not gold_path.is_file():
            raise FileNotFoundError(source_audio if not source_audio.is_file() else gold_path)
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        for source_segment_index, segment in enumerate(gold.get("segments", [])):
            text = str(segment.get("text", "")).strip()
            words = evaluation_words(text)
            if (
                bool(segment.get("overlap"))
                or bool(segment.get("unintelligible"))
                or not words
            ):
                continue
            call_id = f"clear_{len(rows) + 1:03d}"
            audio_relative = Path("audio") / f"{call_id}.wav"
            duration = _crop_wav(
                source_audio,
                output / audio_relative,
                float(segment["start"]),
                float(segment["end"]),
            )
            source_id = _source_id(output / audio_relative)
            reference_relative = Path("references") / f"{call_id}.json"
            reference = {
                "schema_version": 1,
                "source_id": source_id,
                "source_call_id": source_call_id,
                "source_segment_index": source_segment_index,
                "role": str(segment.get("role", "unknown")),
                "text": text,
                "evaluation_words": words,
            }
            _write_json(output / reference_relative, reference)
            rows.append(
                {
                    "call_id": call_id,
                    "source_id": source_id,
                    "audio_file": audio_relative.as_posix(),
                    "reference_file": reference_relative.as_posix(),
                    "audio_duration_sec": round(duration, 6),
                    "source_call_id": source_call_id,
                    "source_segment_index": source_segment_index,
                }
            )
            total_duration += duration
            total_words += len(words)

    if not rows:
        raise ValueError("No intelligible non-overlap Gold segments were found")
    tasks = {
        "schema_version": 1,
        "private": True,
        "benchmark_type": "owner_gold_clear_speech_segments_v1",
        "selection": {
            "overlap": False,
            "unintelligible": False,
            "minimum_reference_words": 1,
            "padding_sec": 0.0,
        },
        "calls": rows,
        "summary": {
            "clip_count": len(rows),
            "audio_duration_sec": round(total_duration, 3),
            "reference_words": total_words,
            "accuracy_status": "diagnostic_only_source_group_holdout_required",
        },
    }
    _write_json(output / "tasks.json", tasks)
    print(json.dumps(tasks["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
