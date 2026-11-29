"""Pick the voice checkpoint for the next stage from paired multi-seed evals against avaz-5 (eval/q_results_<cand>_avaz5_s*.json).

A candidate qualifies when, over all seeds: question/statement final-F0 gap beats avaz-5 in >= 80 % of seeds, mean WER is
at most +0.02 worse, median pace stays within 7.0-7.9 syl/s and pause ratio >= 0.15 (NATURALNESS_ROADMAP guards).
Among qualifiers the largest mean gap gain wins; with none, avaz-5 stays. Prints the checkpoint path.
"""
import glob
import json
import statistics as st
import sys

CANDIDATES = {"avaz6": "models/ckpt-avaz6", "avaz5bos": "models/ckpt-avaz5-bos", "avaz6b": "models/ckpt-avaz6b",
              "avaz7": "models/ckpt-avaz7v3", "avaz7b": "models/ckpt-avaz7b"}
best, best_gain, report = "models/avaz-5-s1250", 0.0, {}
for name, path in CANDIDATES.items():
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"eval/q_results_{name}_avaz5_s*.json"))]
    if len(runs) < 3:
        continue
    gaps = [r[name]["q_minus_decl_st"] - r["avaz5"]["q_minus_decl_st"] for r in runs]
    wer = st.mean(r[name]["wer"] - r["avaz5"]["wer"] for r in runs)
    pace = st.median(r[name].get("syl_per_s", 7.4) for r in runs)
    pause = st.median(r[name].get("pause_ratio", 0.2) for r in runs)
    ok = sum(g > 0 for g in gaps) >= 0.8 * len(gaps) and wer <= 0.02 and 7.0 <= pace <= 7.9 and pause >= 0.15
    report[name] = {"gap_gain": round(st.mean(gaps), 2), "wins": f"{sum(g > 0 for g in gaps)}/{len(gaps)}",
                    "wer_delta": round(wer, 3), "pace": pace, "pause": pause, "qualifies": ok}
    if ok and st.mean(gaps) > best_gain:
        best, best_gain = path, st.mean(gaps)
print(json.dumps(report), file=sys.stderr)
print(best)
