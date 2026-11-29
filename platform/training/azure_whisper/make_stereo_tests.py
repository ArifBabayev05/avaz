"""Build synthetic 8 kHz stereo call recordings (left = operator, right = customer) with interruptions.

Production PBX recordings are stereo, so each speaker sits on their own channel even while talking over
each other. These files exercise the engine's stereo path end to end; references are written next to
each WAV as JSON [{start, role, text}].
Usage: make_stereo_tests.py <rendered_dir> <out_dir> [count]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 8000


def load(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    index = np.linspace(0, len(audio) - 1, int(len(audio) * SR / rate))
    return np.interp(index, np.arange(len(audio)), audio).astype(np.float32)


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(11)
    provenance = json.loads((root / "provenance.json").read_text())
    rows = [json.loads(line) for line in (root / "source-manifest.jsonl").read_text().splitlines()]
    for dialogue in provenance["dialogues"][:count]:
        turns = sorted((r for r in rows if r["source_group_id"] == dialogue["dialogue_id"] and "-turn-" in r["example_id"]),
                       key=lambda r: r["example_id"])
        cursor, placed, reference = 0.3, [], []
        for index, row in enumerate(turns):
            audio = load(root / row["audio_path"])
            role = "operator" if row["voice"] == dialogue["operator_voice"] else "customer"
            if index and rng.random() < 0.4:
                cursor = max(placed[-1][0] + 0.5, cursor - rng.uniform(0.3, 1.0))
            placed.append((cursor, audio, role))
            reference.append({"start": round(cursor, 2), "role": role, "text": row["text"]})
            cursor += len(audio) / SR + rng.uniform(0.1, 0.5)
        length = int((max(start + len(audio) / SR for start, audio, _ in placed) + 0.3) * SR)
        stereo = np.zeros((length, 2), dtype=np.float32)
        for start, audio, role in placed:
            channel = 0 if role == "operator" else 1
            stereo[int(start * SR):int(start * SR) + len(audio), channel] += audio
        stereo += np.random.default_rng(1).normal(0, 0.003, stereo.shape).astype(np.float32)
        stereo /= np.abs(stereo).max() / 0.9
        name = dialogue["dialogue_id"]
        sf.write(out / f"{name}.wav", stereo, SR, subtype="PCM_16")
        (out / f"{name}.json").write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
        print(name, round(length / SR, 1), "s", len(reference), "turns")


if __name__ == "__main__":
    main()
