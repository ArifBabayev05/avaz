"""Speaker separation of the Studio call analysis (tools/demo/calls.py) on REAL two-person speech at telephone quality.

eval_calls.py used chatterbox-v1/refs/spk* clips, several of which turned out to hold two speakers or English speech, and
eval_roles.py uses TTS voices; here every call is two real speakers of one Söhbətgah episode (host and guest: same room,
similar mics, the hard case), taken from the ECAPA speaker clusters of the Avaz-6 data (sentence-complete clips; turns 3-7 s),
alternating 8 turns with 0.25-0.6 s gaps, band-limited to 8 kHz and back. Metric: share of words attributed to the
right speaker after the best label permutation, and how many speakers the analysis found.

python eval_diar_real.py [--calls 12]
"""
import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "train/v6/data"
OUT = ROOT / "eval/diar_real"
os.environ.setdefault("AZCALL_DEMO_STT", str(ROOT / "models/stt-azcall-soup-v1v2"))
os.environ.setdefault("AZCALL_DEMO_STT_DEVICE", "cpu")
os.environ.setdefault("AZCALL_DEMO_ECAPA_DIR", str(ROOT / "models/ecapa-voxceleb"))
sys.path.insert(0, str(ROOT / "project/platform/tools/demo"))


def load16(path: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=16000, mono=True)
    return y.astype(np.float32)


def telephone(y: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.resample(librosa.resample(y, orig_sr=16000, target_sr=8000), orig_sr=8000, target_sr=16000).astype(np.float32)


def build_calls(n: int) -> list[tuple[Path, list]]:
    rows = [json.loads(x) for x in (ROOT / "train/v6/avaz6-v2c.manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["source"] == "sohbetgah-r4" and 3.0 <= r["duration"] <= 20.0]
    by_ep = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by_ep[r["split_group"]][r["speaker"]].append(r)
    eps = [(e, sp) for e, sp in by_ep.items() if sum(len(v) >= 4 for v in sp.values()) >= 2]
    rnd = random.Random(5)
    rnd.shuffle(eps)
    OUT.mkdir(parents=True, exist_ok=True)
    calls = []
    for k, (ep, speakers) in enumerate(eps[:n]):
        a, b = sorted((v for v in speakers.values() if len(v) >= 4), key=len, reverse=True)[:2]
        rnd.shuffle(a)
        rnd.shuffle(b)
        segs, truth, t = [np.zeros(4000, np.float32)], [], 0.25
        for turn in range(8):
            clip = (a if turn % 2 == 0 else b)[turn // 2]
            y = load16(DATA / clip["audio"])
            if len(y) > 7 * 16000:  # a 3-7 s piece of a long clip: call-like turn lengths
                L = int(16000 * rnd.uniform(3.0, 7.0))
                st = rnd.randrange(0, len(y) - L)
                y = y[st:st + L]
            segs.append(y)
            truth.append((t, t + len(y) / 16000, turn % 2))
            gap = rnd.uniform(0.25, 0.6)
            segs.append(np.zeros(int(16000 * gap), np.float32))
            t += len(y) / 16000 + gap
        y = telephone(np.concatenate(segs))
        path = OUT / f"call_{k:02d}.wav"
        sf.write(path, y / max(1e-6, float(np.abs(y).max())) * 0.8, 16000)
        calls.append((path, truth))
    return calls


def score(res: dict, truth: list) -> tuple[float, int]:
    hits = {0: collections.Counter(), 1: collections.Counter()}
    tot = 0
    for tr in res.get("turns") or []:
        # a predicted turn's words are shared out over the true turns it overlaps (one speaker found = one long turn)
        n = max(1, len(str(tr.get("text", "")).split()))
        span = max(1e-3, tr["end"] - tr["start"])
        for s, e, who in truth:
            share = max(0.0, min(e, tr["end"]) - max(s, tr["start"])) / span
            if share > 0:
                hits[who][tr.get("speaker")] += n * share
                tot += n * share
    spks = sorted({k for h in hits.values() for k in h}, key=str)
    if len(spks) <= 1:
        best = max(sum(h.values()) for h in hits.values())
    else:
        best = max(hits[0][s0] + hits[1][s1] for s0 in spks for s1 in spks if s0 != s1)
    return round(best / max(1, tot), 3), len(spks)


def main(n: int) -> None:
    import calls as studio  # after the env above
    results = []
    for path, truth in build_calls(n):
        res = studio.process(str(path), mode="stt")
        acc, nspk = score(res, truth)
        results.append({"call": path.name, "word_speaker_acc": acc, "speakers_found": nspk,
                        "note": res.get("diarization_note")})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    accs = [r["word_speaker_acc"] for r in results]
    summary = {"calls": len(results), "mean_acc": round(float(np.mean(accs)), 3), "min_acc": min(accs),
               "two_speakers_found": sum(r["speakers_found"] == 2 for r in results)}
    (OUT / "results.json").write_text(json.dumps({"summary": summary, "calls": results}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=12)
    main(ap.parse_args().calls)
