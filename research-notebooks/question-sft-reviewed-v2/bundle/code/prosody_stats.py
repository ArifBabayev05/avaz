"""Prosody proxies for "does it sound like real Azerbaijani speech": F0 median/range (semitones), speaking rate
(syllables/s, vowels counted from the text when given), pause ratio, and energy dynamics. Compare a folder of
synthesised wavs against a folder of real clips; the closer the distributions, the more native the rhythm/intonation.
Usage: prosody_stats.py --wavs work/tts-eval/az-t3-v1-step1500/arif --ref work/tts-data/youtube-az-v1/audio --ref-limit 300
       [--results results.jsonl]  (synth_local.py's results give the text per wav for syllable rate)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import librosa
import numpy as np

VOWELS = "aeəıioöuü"


def stats(path: str, text: str | None = None) -> dict | None:
    y, sr = librosa.load(path, sr=16000, mono=True)
    if len(y) < sr * 0.5:
        return None
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f0 = f0[voiced & np.isfinite(f0)] if f0 is not None else np.array([])
    if len(f0) < 10:
        return None
    st = 12 * np.log2(f0 / np.median(f0))
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    thr = np.percentile(rms, 90) * 0.12
    pause = float(np.mean(rms < thr))
    out = {"f0_median_hz": round(float(np.median(f0)), 1), "f0_range_st": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2),
           "f0_std_st": round(float(np.std(st)), 2), "pause_ratio": round(pause, 3), "dur_s": round(len(y) / sr, 2),
           "rms_dyn_db": round(float(20 * np.log10(np.percentile(rms, 95) / (np.percentile(rms, 20) + 1e-6))), 1)}
    if text:
        syl = sum(ch in VOWELS for ch in text.lower())
        speech_s = (len(y) / sr) * (1 - pause)
        out["syl_per_s"] = round(syl / max(speech_s, 0.1), 2)
    return out


def summarize(rows: list[dict]) -> dict:
    keys = ["f0_range_st", "f0_std_st", "pause_ratio", "rms_dyn_db", "syl_per_s"]
    return {k: round(float(np.median([r[k] for r in rows if k in r])), 2) for k in keys if any(k in r for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wavs", required=True)
    parser.add_argument("--results", help="synth_local.py results.jsonl (text per wav index)")
    parser.add_argument("--ref", help="folder of real clips (flac/wav)")
    parser.add_argument("--ref-manifest", help="manifest.jsonl with audio+text for the reference clips")
    parser.add_argument("--ref-limit", type=int, default=200)
    args = parser.parse_args()
    texts = {}
    if args.results:
        for line in open(args.results, encoding="utf-8"):
            r = json.loads(line)
            if "index" in r:
                texts[f"{r['index']:02d}"] = r["text"]
    synth = []
    for p in sorted(glob.glob(os.path.join(args.wavs, "*.wav"))):
        s = stats(p, texts.get(Path(p).stem))
        if s:
            synth.append(s)
    print(json.dumps({"synth_n": len(synth), "synth": summarize(synth)}, ensure_ascii=False))
    if args.ref:
        ref_texts = {}
        if args.ref_manifest:
            for line in open(args.ref_manifest, encoding="utf-8"):
                r = json.loads(line)
                ref_texts[Path(r["audio"]).stem] = r["text"]
        files = sorted(glob.glob(os.path.join(args.ref, "*.flac")) + glob.glob(os.path.join(args.ref, "*.wav")))
        rng = np.random.default_rng(0)
        files = list(rng.choice(files, size=min(args.ref_limit, len(files)), replace=False))
        real = [s for s in (stats(p, ref_texts.get(Path(p).stem)) for p in files) if s]
        print(json.dumps({"real_n": len(real), "real": summarize(real)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
