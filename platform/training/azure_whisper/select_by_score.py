"""Pick one candidate per clip from acoustic_rescore.py scores and report dev accuracy.

score = sum over models of logP + bonus * tokens   (+ prior for LLM-fused candidates)
Grid-searches `bonus` and `fused_prior` on the given packet (dev) and writes the selection dump for the
best setting (or for fixed --bonus/--fused-prior, to apply dev-tuned values on a test set).
Usage: select_by_score.py <packet> <scores.json> <out_dump.json> [--bonus B --fused-prior P]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_score import norm  # noqa: E402

FUSED_PREFIXES = ("F", "fix", "fuse")


def choose(scores: dict, bonus: float, fused_prior: float) -> dict:
    picked = {}
    for clip, cands in scores.items():
        best = max(cands.items(), key=lambda kv: sum(kv[1]["logp"].values()) + bonus * kv[1]["tokens"]
                   + (fused_prior if kv[0].startswith(FUSED_PREFIXES) else 0.0))
        picked[clip] = {"text": best[1]["text"], "picked": best[0]}
    return picked


def accuracy(packet: Path, dump: dict) -> float:
    gold_dir = next((packet / "gold" / "drafts").iterdir())
    refs, hyps = [], []
    for path in sorted(gold_dir.glob("call_*.json")):
        ref = norm(" ".join(s.get("text", "") for s in json.loads(path.read_text())["segments"] if not s.get("unintelligible")))
        if ref and path.stem in dump:
            refs.append(ref)
            hyps.append(norm(dump[path.stem]["text"]))
    out = jiwer.process_words(refs, hyps)
    words = sum(len(r.split()) for r in refs)
    return 1 - (out.substitutions + out.deletions + out.insertions) / words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet")
    parser.add_argument("scores")
    parser.add_argument("out")
    parser.add_argument("--bonus", type=float)
    parser.add_argument("--fused-prior", type=float)
    args = parser.parse_args()
    scores = json.loads(Path(args.scores).read_text())
    packet = Path(args.packet)
    if args.bonus is not None:
        best = (None, args.bonus, args.fused_prior or 0.0)
    else:
        grid = []
        for bonus in [b / 2 for b in range(0, 13)]:
            for prior in [0, 2, 4, 6, 8, 12, 16]:
                grid.append((accuracy(packet, choose(scores, bonus, prior)), bonus, prior))
        grid.sort(reverse=True)
        for acc, bonus, prior in grid[:5]:
            print(f"{acc * 100:6.2f}%  bonus={bonus}  fused_prior={prior}")
        best = grid[0]
    picked = choose(scores, best[1], best[2])
    Path(args.out).write_text(json.dumps(picked, ensure_ascii=False, indent=1))
    counts: dict = {}
    for item in picked.values():
        counts[item["picked"]] = counts.get(item["picked"], 0) + 1
    print("picked:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    if args.bonus is not None:
        print(f"accuracy {accuracy(packet, picked) * 100:.2f}% with bonus={best[1]} fused_prior={best[2]}")


if __name__ == "__main__":
    main()
