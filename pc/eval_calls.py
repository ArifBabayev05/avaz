"""Role/speaker separation check for the Studio call analysis (tools/demo/calls.py) on synthetic 2-speaker calls built
from real human reference clips (different speakers), mono mix with short gaps. Reports diarization accuracy
(fraction of words attributed to the right speaker after the best label permutation)."""
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(r"C:\Users\user\Desktop\Projects\Avaz")
REFS = ROOT / "restore-base/AzCall/work/tts-data/chatterbox-v1/refs"
OUT = ROOT / "eval/calls"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("AZCALL_DEMO_STT", str(ROOT / "models/stt-azcall-soup-v1v2"))
os.environ.setdefault("AZCALL_DEMO_STT_DEVICE", "cpu")
sys.path.insert(0, str(ROOT / "project/platform/tools/demo"))
import calls  # noqa: E402


def load16(p):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    n = int(len(y) * 16000 / sr)
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)


def build(pair, seed):
    rnd = np.random.default_rng(seed)
    a, b = load16(REFS / f"{pair[0]}.wav"), load16(REFS / f"{pair[1]}.wav")
    segs, truth, t = [], [], 0.0
    for k in range(6):  # alternate A,B with 2-4 s pieces of each speaker's clip
        x = a if k % 2 == 0 else b
        L = int(16000 * rnd.uniform(2.0, 4.0))
        st = int(rnd.integers(0, max(1, len(x) - L)))
        piece = x[st:st + L]
        segs += [piece, np.zeros(int(16000 * 0.4), np.float32)]
        truth.append((t, t + len(piece) / 16000, k % 2))
        t += len(piece) / 16000 + 0.4
    y = np.concatenate(segs)
    path = OUT / f"call_{pair[0]}_{pair[1]}.wav"
    sf.write(path, y / max(1e-6, np.abs(y).max()) * 0.8, 16000)
    return path, truth


def score(res, truth):
    turns = res.get("turns") or res.get("utterances") or []
    hits = {0: {}, 1: {}}
    tot = 0
    for tr in turns:
        mid = (tr["start"] + tr["end"]) / 2
        spk = tr.get("speaker")
        for s, e, who in truth:
            if s <= mid <= e:
                n = max(1, len(str(tr.get("text", "")).split()))
                hits[who][spk] = hits[who].get(spk, 0) + n
                tot += n
    best = 0
    spks = sorted({k for h in hits.values() for k in h}, key=str)
    for s0 in spks:
        for s1 in spks:
            if s0 != s1:
                best = max(best, hits[0].get(s0, 0) + hits[1].get(s1, 0))
    if len(spks) == 1:
        best = max(sum(h.values()) for h in hits.values())
    return round(best / max(1, tot), 3), len(spks)


pairs = [("spk000", "spk003"), ("spk001", "spk004"), ("spk002", "spk005"), ("spk010", "spk020"), ("spk030", "spk041")]
rows = []
for i, pair in enumerate(pairs):
    if not all((REFS / f"{p}.wav").exists() for p in pair):
        continue
    path, truth = build(pair, i)
    res = calls.process(str(path), mode="call")
    acc, nspk = score(res, truth)
    rows.append({"pair": pair, "word_speaker_acc": acc, "speakers_found": nspk, "keys": list(res)[:12]})
    print(json.dumps(rows[-1]), flush=True)
(OUT / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
