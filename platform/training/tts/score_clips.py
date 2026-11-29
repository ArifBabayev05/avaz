"""Score every pseudo-labelled clip for TTS suitability and embed its speaker.

For each manifest row: duration, SNR proxy (dB between loud and quiet frame energy), clipping ratio,
leading/trailing silence, speech ratio, and an ECAPA speaker embedding (speechbrain). Optionally a
DNSMOS P.835 quality score (speechmos: SIG/BAK/OVRL). Output: <out>/clips.parquet-like JSONL + embeddings .npy, consumed by
select_speakers.py. Resumable (skips clip ids already in the output); --shards N runs N processes in parallel
(select_speakers.py reads clips*.jsonl / embeddings*.npy). DNSMOS runs only on clips passing cheap gates.
Usage: score_clips.py --manifest work/tts-data/youtube-az-v1/manifest.jsonl --root work/tts-data --out work/tts-data/scores
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def snr_db(x: np.ndarray, sr: int, frame_ms: int = 25) -> tuple[float, float, float, float]:
    """Energy-percentile SNR proxy plus speech ratio and lead/tail silence (seconds)."""
    n = max(1, int(sr * frame_ms / 1000))
    frames = x[: len(x) // n * n].reshape(-1, n)
    energy = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    loud, quiet = np.percentile(energy, 90), np.percentile(energy, 10)
    thresh = quiet + 0.4 * (loud - quiet)
    speech = energy > thresh
    lead = int(np.argmax(speech)) * n / sr if speech.any() else len(x) / sr
    tail = int(np.argmax(speech[::-1])) * n / sr if speech.any() else 0.0
    return float(loud - quiet), float(speech.mean()), float(lead), float(tail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True, help="dir that contains <source>/audio/...")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dnsmos", action="store_true", help="also compute DNSMOS SIG/BAK/OVRL (slower)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1, help="split the manifest across processes")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f".shard{args.shard}" if args.shards > 1 else ""
    rows_path, emb_path = out / f"clips{suffix}.jsonl", out / f"embeddings{suffix}.npy"
    done = {json.loads(l)["id"] for l in rows_path.read_text().splitlines()} if rows_path.is_file() else set()
    embeddings = list(np.load(emb_path)) if emb_path.is_file() else []

    import torch  # noqa: PLC0415
    from speechbrain.inference.speaker import EncoderClassifier  # noqa: PLC0415

    torch.set_num_threads(args.threads)
    encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                             savedir=str(out / "_ecapa"), run_opts={"device": "cpu"})
    mos = None
    if args.dnsmos:
        from speechmos import dnsmos  # noqa: PLC0415

        mos = dnsmos
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    rows = [r for i, r in enumerate(rows) if i % args.shards == args.shard]
    if args.limit:
        rows = rows[: args.limit]
    handle = rows_path.open("a", encoding="utf-8")
    count = 0
    for row in rows:
        clip_id = Path(row["audio"]).stem
        if clip_id in done:
            continue
        path = Path(args.root) / row["audio"]
        try:
            x, sr = sf.read(path, dtype="float32")
        except Exception as error:  # unreadable clip: skip, keep going
            print(json.dumps({"id": clip_id, "error": type(error).__name__}), file=sys.stderr)
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        snr, speech_ratio, lead, tail = snr_db(x, sr)
        clip_ratio = float(np.mean(np.abs(x) > 0.99))
        # Speaker identity and quality are judged on the middle of the clip: 10 s is plenty for ECAPA and
        # DNSMOS (1.3 s per 20 s clip otherwise), and it skips the clip edges where the cut may fall mid-word.
        mid = len(x) // 2
        crop = x[max(0, mid - 5 * sr): mid + 5 * sr]
        with torch.no_grad():
            emb = encoder.encode_batch(torch.from_numpy(crop)[None]).squeeze().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        embeddings.append(emb.astype(np.float32))
        record = {"id": clip_id, "media": row.get("media"), "audio": row["audio"], "text": row["text"],
                  "duration": round(len(x) / sr, 3), "agreement": row.get("agreement"), "snr_db": round(snr, 2),
                  "speech_ratio": round(speech_ratio, 3), "lead_sil": round(lead, 2), "tail_sil": round(tail, 2),
                  "clip_ratio": round(clip_ratio, 5), "emb_index": len(embeddings) - 1}
        cheap_ok = 2.0 <= record["duration"] <= 20.0 and snr >= 12.0 and (row.get("agreement") or 0) >= 0.8 and clip_ratio <= 0.001
        if mos is not None and cheap_ok:
            try:
                scores = mos.run(crop[: 8 * sr], sr=sr)
                record.update({k: round(float(scores[k]), 3) for k in ("sig_mos", "bak_mos", "ovrl_mos") if k in scores})
            except Exception:  # noqa: BLE001
                record["ovrl_mos"] = None
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        count += 1
        if count % 200 == 0:
            handle.flush()
            np.save(emb_path, np.stack(embeddings))
            print(json.dumps({"scored": count, "total_rows": len(rows)}), flush=True)
    handle.close()
    np.save(emb_path, np.stack(embeddings))
    print(json.dumps({"scored": count, "done": True}))


if __name__ == "__main__":
    main()
