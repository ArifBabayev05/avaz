"""Pick clean single-speaker TTS training data out of the scored pseudo-labelled clips.

1. Keep clips that pass quality gates (SNR, DNSMOS, speech ratio, teacher agreement, duration, no clipping).
2. Cluster speaker embeddings within each video (few speakers per video), then merge cluster centroids
   across videos so the same host/guest appearing in many videos becomes one speaker.
3. Report hours of clean speech per speaker and write a TTS manifest for the top speakers.
Usage: select_speakers.py --scores work/tts-data/scores --out work/tts-data/tts-v1 [--min-hours 0.5] [--top 40]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def cluster(embs: np.ndarray, threshold: float) -> np.ndarray:
    """Average-linkage agglomerative clustering on cosine distance (small n)."""
    from scipy.cluster.hierarchy import fcluster, linkage  # noqa: PLC0415

    if len(embs) == 1:
        return np.zeros(1, dtype=int)
    return fcluster(linkage(embs, method="average", metric="cosine"), t=threshold, criterion="distance") - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-snr", type=float, default=15.0)
    parser.add_argument("--min-ovrl", type=float, default=2.9, help="DNSMOS OVRL floor (ignored when absent)")
    parser.add_argument("--min-sig", type=float, default=3.2)
    parser.add_argument("--min-agree", type=float, default=0.85)
    parser.add_argument("--min-dur", type=float, default=2.0)
    parser.add_argument("--max-dur", type=float, default=20.0)
    parser.add_argument("--within", type=float, default=0.45, help="cosine distance to split speakers inside a video")
    parser.add_argument("--across", type=float, default=0.30, help="cosine distance to merge speakers across videos")
    parser.add_argument("--min-hours", type=float, default=0.5)
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    scores = Path(args.scores)
    rows, chunks, offset = [], [], 0
    for clip_file in sorted(scores.glob("clips*.jsonl")):
        emb_file = scores / clip_file.name.replace("clips", "embeddings").replace(".jsonl", ".npy")
        if not emb_file.is_file():
            continue
        e = np.load(emb_file)
        for line in clip_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["emb_index"] < len(e):
                r["emb_index"] += offset
                rows.append(r)
        chunks.append(e)
        offset += len(e)
    embs = np.concatenate(chunks) if chunks else np.zeros((0, 192), dtype=np.float32)

    def ok(r: dict) -> bool:
        if not (args.min_dur <= r["duration"] <= args.max_dur) or r["clip_ratio"] > 0.001:
            return False
        if r["snr_db"] < args.min_snr or not (0.35 <= r["speech_ratio"] <= 0.97) or (r.get("agreement") or 0) < args.min_agree:
            return False
        if r.get("ovrl_mos") is not None and (r["ovrl_mos"] < args.min_ovrl or (r.get("sig_mos") or 5) < args.min_sig):
            return False
        return True

    clean = [r for r in rows if ok(r)]
    print(json.dumps({"clips": len(rows), "clean": len(clean), "clean_hours": round(sum(r["duration"] for r in clean) / 3600, 1),
                      "all_hours": round(sum(r["duration"] for r in rows) / 3600, 1)}))
    # Within-video speaker clusters.
    by_media: dict[str, list[dict]] = defaultdict(list)
    for r in clean:
        by_media[r["media"]].append(r)
    centroids, members = [], []  # one entry per (media, local cluster)
    for media, group in by_media.items():
        e = np.stack([embs[r["emb_index"]] for r in group])
        labels = cluster(e, args.within)
        for lab in np.unique(labels):
            idx = [i for i, l in enumerate(labels) if l == lab]
            c = e[idx].mean(axis=0)
            centroids.append(c / (np.linalg.norm(c) + 1e-9))
            members.append([group[i] for i in idx])
    # Across-video merge of local clusters into global speakers.
    glob = cluster(np.stack(centroids), args.across) if centroids else np.array([], dtype=int)
    speakers: dict[int, list[dict]] = defaultdict(list)
    for g, mem in zip(glob, members):
        speakers[int(g)].extend(mem)
    table = sorted(((sum(r["duration"] for r in mem) / 3600, sid, mem) for sid, mem in speakers.items()), reverse=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    with (out / "speakers.tsv").open("w", encoding="utf-8") as table_file, (out / "manifest.jsonl").open("w", encoding="utf-8") as man:
        table_file.write("speaker\thours\tclips\tvideos\tmean_snr\tmean_ovrl\tsample_text\n")
        for rank, (hours, sid, mem) in enumerate(table):
            name = f"spk{rank:03d}"
            videos = len({r["media"] for r in mem})
            ovrl = [r["ovrl_mos"] for r in mem if r.get("ovrl_mos") is not None]
            table_file.write(f"{name}\t{hours:.2f}\t{len(mem)}\t{videos}\t{np.mean([r['snr_db'] for r in mem]):.1f}\t"
                             f"{np.mean(ovrl) if ovrl else float('nan'):.2f}\t{mem[0]['text'][:70]}\n")
            if rank < args.top and hours >= args.min_hours:
                kept += len(mem)
                for r in mem:
                    man.write(json.dumps({"audio": r["audio"], "text": r["text"], "speaker": name, "duration": r["duration"],
                                          "media": r["media"], "snr_db": r["snr_db"], "ovrl_mos": r.get("ovrl_mos")},
                                         ensure_ascii=False) + "\n")
    top = [(f"spk{i:03d}", round(h, 2)) for i, (h, _, _) in enumerate(table[: args.top]) if h >= args.min_hours]
    print(json.dumps({"speakers_total": len(table), "selected_speakers": len(top), "selected_clips": kept,
                      "selected_hours": round(sum(h for _, h in top), 1), "top": top[:12]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
