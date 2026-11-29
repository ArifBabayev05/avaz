"""Pick reference clips whose natural prosody matches real Azerbaijani speech (Chatterbox synthesis / live agent).

Chatterbox copies much of the reference clip's style (pace, pitch range, energy), so the reference decides how
native the output sounds as much as the checkpoint does. Every clip of a speaker (default 4-10 s) is scored by its
distance to the real-speech targets measured with prosody_stats.py (F0 range ~13 st, ~6.2 syl/s, pause ratio ~0.2),
penalised for low SNR / clipping / odd length; ranked.jsonl is written and the top-N clips are copied to <out>/.
Usage: pick_refs.py --manifest work/tts-data/owner-voice-v1/manifest.jsonl --root work/tts-data --speaker arif --out work/tts-eval/refs-arif
       pick_refs.py --wavs 'some/dir/*.wav' --out refs   (no text -> speaking rate not scored)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prosody_stats import stats  # noqa: E402


def snr_db(y: np.ndarray, n: int = 400) -> float:
    f = y[: len(y) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-10)
    return float(np.percentile(e, 90) - np.percentile(e, 10))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", help="manifest.jsonl with audio+text(+speaker)")
    parser.add_argument("--root", default=".", help="audio paths in the manifest are relative to this")
    parser.add_argument("--speaker")
    parser.add_argument("--wavs", help="glob of wavs (alternative to --manifest)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--min-dur", type=float, default=4.0)
    parser.add_argument("--max-dur", type=float, default=10.0)
    parser.add_argument("--target-f0-range", type=float, default=13.0, help="semitones (real az speech, prosody_stats.py)")
    parser.add_argument("--target-syl", type=float, default=6.2, help="syllables/s")
    parser.add_argument("--target-pause", type=float, default=0.2)
    args = parser.parse_args()

    items: list[tuple[str, str | None]] = []
    if args.manifest:
        for line in open(args.manifest, encoding="utf-8"):
            row = json.loads(line)
            if args.speaker and row.get("speaker") != args.speaker:
                continue
            items.append((str(Path(args.root) / row["audio"]), row.get("text")))
    else:
        items = [(p, None) for p in sorted(glob.glob(args.wavs))]
    ranked = []
    for path, text in items:
        y, sr = librosa.load(path, sr=16000, mono=True)
        dur = len(y) / sr
        if not (args.min_dur <= dur <= args.max_dur):
            continue
        s = stats(path, text)
        if not s:
            continue
        snr, clip = snr_db(y), float(np.mean(np.abs(y) > 0.99))
        d = ((s["f0_range_st"] - args.target_f0_range) / 3.0) ** 2 + ((s["pause_ratio"] - args.target_pause) / 0.1) ** 2
        if "syl_per_s" in s:
            d += ((s["syl_per_s"] - args.target_syl) / 0.8) ** 2
        score = float(np.sqrt(d)) + max(0.0, 25.0 - snr) / 5.0 + (5.0 if clip > 0.001 else 0.0)
        ranked.append({"audio": path, "score": round(score, 3), "snr_db": round(snr, 1), **s, "text": text})
    ranked.sort(key=lambda r: r["score"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ranked.jsonl").open("w", encoding="utf-8") as f:
        for r in ranked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import soundfile as sf  # noqa: PLC0415

    for i, r in enumerate(ranked[: args.top], 1):
        # Trim leading/trailing silence: a reference that ends in a long pause makes Chatterbox stop after a
        # fraction of a second (measured: WER 0.91 with an untrimmed 6.9 s clip vs 0.05 with a tight one).
        y, sr = librosa.load(r["audio"], sr=None, mono=True)
        trimmed, _ = librosa.effects.trim(y, top_db=35)
        pad = np.zeros(int(0.08 * sr), dtype=np.float32)
        sf.write(out / f"ref{i}.wav", np.concatenate([pad, trimmed, pad]), sr, subtype="PCM_16")
        print(f"ref{i}: score {r['score']} f0_range {r['f0_range_st']} st syl/s {r.get('syl_per_s')} pause {r['pause_ratio']} "
              f"snr {r['snr_db']} dur {r['dur_s']} s <- {Path(r['audio']).name}")
    print(f"{len(ranked)} candidates ranked -> {out}")


if __name__ == "__main__":
    main()
