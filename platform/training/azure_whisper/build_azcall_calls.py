"""Build a training set from AzCall's own call recordings without leaking Gold.

Labels are the cloud-ensemble transcripts already stored in public/data/sounds_2_benchmark.json
(already paid for, no new API calls). Every time range that any Gold packet clipped from a
call (plus a safety margin) is removed, and only segments whose mean word probability clears
--min-probability are kept. Output: <out>/audio/*.flac + manifest.jsonl (16 kHz mono).

Caveat recorded in the manifest: the remaining audio shares speakers and channels with the Gold
clips, so Gold scores of a model trained on it can be optimistic. Always compare with a run
trained without this source.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.audio import load_pcm16_mono, resample_swr  # noqa: E402
from azcall.stt_benchmark import file_source_id  # noqa: E402

SAMPLE_RATE = 16000


def gold_windows(margin: float) -> dict[str, list[tuple[float, float]]]:
    windows: dict[str, list[tuple[float, float]]] = {}
    packets = glob.glob(str(ROOT / "work" / "gold-review-*-private")) + glob.glob(
        str(ROOT / "work" / "*gold*" )
    )
    for packet in sorted(set(packets)):
        tasks = Path(packet) / "tasks.json"
        if not tasks.is_file():
            continue
        for call in json.loads(tasks.read_text(encoding="utf-8")).get("calls", []):
            provenance = call.get("clip_provenance") or {}
            source = provenance.get("original_source_id") or call.get("source_id")
            start = float(provenance.get("source_start", 0.0))
            end = float(provenance.get("source_end", 1e9 if not provenance else start))
            windows.setdefault(source, []).append((start - margin, end + margin))
    return windows


def parse(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(ROOT / "public/data/sounds_2_benchmark.json"))
    parser.add_argument("--audio-dir", default=str(ROOT / "public/sounds_2"))
    parser.add_argument("--out", default=str(ROOT / "work/datasets/azcall-calls-pseudo-v1"))
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--min-probability", type=float, default=0.80)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    blocked = gold_windows(args.margin)
    benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    rows, dropped = [], {"gold_overlap": 0, "low_probability": 0, "too_long": 0}
    for call in benchmark["calls"]:
        path = Path(args.audio_dir) / call["filename"]
        source_id = file_source_id(path)
        windows = blocked.get(source_id, [])
        pcm, rate = load_pcm16_mono(path)
        audio = np.asarray(resample_swr(pcm.astype(np.float32), rate, SAMPLE_RATE), dtype=np.float32) / 32768
        segments = []
        for segment in parse(call["transcript_segments"]) or []:
            words = segment.get("words") or []
            if float(segment["end"]) - float(segment["start"]) <= args.max_seconds or not words:
                segments.append(segment)
                continue
            # Split long turns at word boundaries into chunks of at most ~15 s.
            chunk: list[dict] = []
            for word in words + [None]:
                if word is not None and (not chunk or float(word["end"]) - float(chunk[0]["start"]) <= 15):
                    chunk.append(word)
                    continue
                if chunk:
                    segments.append({**segment, "start": chunk[0]["start"], "end": chunk[-1]["end"],
                                     "text": " ".join(str(w["text"]) for w in chunk), "words": chunk})
                chunk = [word] if word is not None else []
        for index, segment in enumerate(segments):
            start, end = float(segment["start"]), float(segment["end"])
            words = segment.get("words") or []
            probabilities = [float(w["probability"]) for w in words if w.get("probability") is not None]
            text = " ".join(str(segment.get("text", "")).split())
            if not text:
                continue
            if any(start < w_end and end > w_start for w_start, w_end in windows):
                dropped["gold_overlap"] += 1
                continue
            if not probabilities or float(np.mean(probabilities)) < args.min_probability:
                dropped["low_probability"] += 1
                continue
            if end - start > args.max_seconds or end - start < 0.6:
                dropped["too_long"] += 1
                continue
            clip = audio[int(max(0, start - 0.1) * SAMPLE_RATE): int((end + 0.1) * SAMPLE_RATE)]
            name = f"{call['id']}-{index:03d}.flac"
            sf.write(out / "audio" / name, np.clip(clip, -1, 1), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            rows.append({
                "audio": f"azcall-calls-pseudo-v1/audio/{name}",
                "text": text,
                "source": "azcall-calls-pseudo-v1",
                "role": segment.get("role"),
                "split": "train",
                "duration": round(len(clip) / SAMPLE_RATE, 3),
                "label_origin": "cloud_ensemble_pseudo_label",
                "mean_probability": round(float(np.mean(probabilities)), 4),
                "gold_leak_risk": "same_call_different_time",
            })
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "minutes": round(sum(r["duration"] for r in rows) / 60, 1), "dropped": dropped}))


if __name__ == "__main__":
    main()
