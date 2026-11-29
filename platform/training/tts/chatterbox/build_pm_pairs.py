"""Pace-matched DPO pairs from gen_candidates.py output (candidates.jsonl): per sentence the pair with the largest WER
gap (>= --min-gap) among takes whose pace differs by <= --max-dpace syl/s with the chosen take NOT slower and whose pause
ratios differ by <= --max-dpause. With --judged (judge_slips_claude.py output) the gap is measured in Claude-judged real
slips per word (slip_rate) instead of the raw STT-proxy WER, which also counts ASR spelling artefacts. Owner A/B 2026-10-15: pairs that let "slower" win teach the model to drawl (dpo-r, dpo-i
lost); these pace-matched pairs made az-t3-v4-dpo-pm, the A/B winner. Writes pairs.jsonl rows in gen_candidates' format.
Usage: build_pm_pairs.py --candidates DIR/candidates.jsonl --out DIR/pairs-pm.jsonl [--judged DIR/judged.jsonl]
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from collections import defaultdict

FIELDS = ("seed", "tokens", "wav", "reward", "wer", "raw_wer", "syl_s", "f0_range_st", "pause_ratio", "early_stop", "mos", "n_tokens",
          "has_eos", "audio_s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--max-dpace", type=float, default=0.5)
    ap.add_argument("--max-dpause", type=float, default=0.05)
    ap.add_argument("--judged", help="judge_slips_claude.py rows: rank by slip_rate instead of WER")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.candidates, encoding="utf-8") if l.strip()]
    if a.judged:
        judged = {}
        for l in open(a.judged, encoding="utf-8"):
            if l.strip():
                j = json.loads(l)
                judged[(j["ref"], j["sid"], j["seed"])] = j["slip_rate"]
        for r in rows:
            r["raw_wer"] = r.get("wer")
            if r.get("wer") is not None:  # unjudged takes (a failed request) keep their WER
                r["wer"] = judged.get((r["ref"], r["sid"], r["seed"]), r["wer"])
    by = defaultdict(list)
    for r in rows:
        if r.get("wer") is not None and r.get("syl_s") is not None:
            by[(r["ref"], r["sid"])].append(r)
    out = []
    for (ref, sid), rs in sorted(by.items()):
        best = None
        for c, j in itertools.permutations(rs, 2):
            if c.get("early_stop") or j.get("early_stop") or not c.get("has_eos"):
                continue
            gap, d = j["wer"] - c["wer"], c["syl_s"] - j["syl_s"]
            if gap < a.min_gap or abs(d) > a.max_dpace or d < 0:
                continue
            if abs((c.get("pause_ratio") or 0) - (j.get("pause_ratio") or 0)) > a.max_dpause:
                continue
            key = (gap, -abs(d))
            if best is None or key > best[0]:
                best = (key, c, j)
        if best:
            _, c, j = best
            out.append({"sid": sid, "ref": ref, "text": c["text"], "cond": c["cond"], "margin": round(2 * (j["wer"] - c["wer"]), 4),
                        "chosen": {k: c.get(k) for k in FIELDS}, "rejected": {k: j.get(k) for k in FIELDS}})
    with open(a.out, "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    if out:
        print(json.dumps({"pairs": len(out), "sentences": len(by),
                          "chosen_wer": round(st.mean(p["chosen"]["wer"] for p in out), 3),
                          "rejected_wer": round(st.mean(p["rejected"]["wer"] for p in out), 3),
                          "pace_chosen_minus_rejected": round(st.mean(p["chosen"]["syl_s"] - p["rejected"]["syl_s"] for p in out), 3)}))
    else:
        print(json.dumps({"pairs": 0, "sentences": len(by)}))


if __name__ == "__main__":
    main()
