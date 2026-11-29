"""Re-mix rendered synthetic dialogues into overlap-heavy call-center conversations.

Real call clips have ~28% of words inside overlapped two-speaker speech, which our models miss. This
builds training clips (<=28 s) from the per-turn TTS renders (rendered-*/source-audio/<id>-turn-NN.wav,
texts from source-manifest.jsonl) with:
  - turn starts that cut into the previous turn (interruptions, 0.2-1.2 s overlap),
  - short backchannels ("hə", "bəli", "aha", ...) voiced by the listener on top of the speaker,
  - per-speaker gain differences and phone-line effects are applied later by train.py.
Labels follow the Gold convention: utterances serialized by their start time, each written in full.
Output: <out>/audio/*.flac + manifest.jsonl (source "overlap-synthetic").
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
BACKCHANNELS = ["hə", "bəli", "aha", "hı", "yaxşı", "hə hə", "bəli bəli", "başa düşdüm", "aydındır", "oldu"]


def load(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SR:
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * SR / rate))
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rendered", nargs="+", required=True, help="rendered-* dirs with source-manifest.jsonl")
    parser.add_argument("--backchannels", required=True, help="dir with <voice>/<n>.wav and index.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-seconds", type=float, default=28.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    bc_index = json.loads((Path(args.backchannels) / "index.json").read_text())  # voice -> [{file,text}]
    rows = []
    for rendered in map(Path, args.rendered):
        turns = defaultdict(list)
        provenance = json.loads((rendered / "provenance.json").read_text())
        voices = {d["dialogue_id"]: (d["operator_voice"], d["customer_voice"]) for d in provenance["dialogues"]}
        for line in (rendered / "source-manifest.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "-turn-" in row["example_id"]:
                turns[row["source_group_id"]].append(row)
        for dialogue_id, items in turns.items():
            items.sort(key=lambda r: r["example_id"])
            op_voice, cu_voice = voices[dialogue_id]
            timeline, cursor = [], 0.15
            for index, item in enumerate(items):
                audio = load(rendered / item["audio_path"])
                role = "operator" if item.get("voice") == op_voice else "customer"
                if index and rng.random() < 0.45:  # interruption: start before the previous turn ends
                    cursor = max(timeline[-1]["start"] + 0.4, cursor - rng.uniform(0.2, 1.2))
                timeline.append({"start": cursor, "audio": audio, "text": item["text"], "role": role})
                listener_voice = cu_voice if role == "operator" else op_voice
                duration = len(audio) / SR
                if duration > 2.5 and rng.random() < 0.5 and bc_index.get(listener_voice):
                    bc = rng.choice(bc_index[listener_voice])
                    bc_audio = load(Path(args.backchannels) / bc["file"])
                    bc_start = cursor + rng.uniform(0.8, duration - 0.8)
                    timeline.append({"start": bc_start, "audio": bc_audio, "text": bc["text"],
                                     "role": "customer" if role == "operator" else "operator"})
                cursor += duration + rng.uniform(0.05, 0.5)
            timeline.sort(key=lambda u: u["start"])
            # Cut the conversation into <= max-seconds windows on utterance boundaries.
            window: list[dict] = []
            for utterance in timeline + [None]:
                end_if_added = None if utterance is None else utterance["start"] + len(utterance["audio"]) / SR
                if utterance is not None and (not window or end_if_added - window[0]["start"] <= args.max_seconds):
                    window.append(utterance)
                    continue
                if len(window) >= 2:
                    base = window[0]["start"]
                    length = max(u["start"] - base + len(u["audio"]) / SR for u in window) + 0.2
                    mix = np.zeros(int(length * SR), dtype=np.float32)
                    gains = {"operator": rng.uniform(0.6, 1.0), "customer": rng.uniform(0.35, 0.9)}
                    for u in window:
                        left = int((u["start"] - base) * SR)
                        mix[left:left + len(u["audio"])] += u["audio"] * gains[u["role"]]
                    peak = float(np.max(np.abs(mix))) or 1.0
                    mix = mix / peak * 0.9
                    name = f"{dialogue_id}-{int(base * 1000):06d}.flac"
                    sf.write(out / "audio" / name, mix, SR, format="FLAC", subtype="PCM_16")
                    rows.append({"audio": f"{out.name}/audio/{name}", "source": "overlap-synthetic",
                                 "text": " ".join(u["text"] for u in window),
                                 "split": "validation" if hash(dialogue_id) % 50 == 0 else "train",
                                 "duration": round(len(mix) / SR, 3)})
                window = [utterance] if utterance is not None else []
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"clips": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 1)}))


if __name__ == "__main__":
    main()
