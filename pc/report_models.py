"""One table of every voice checkpoint measured so far against avaz-5 (the product voice), from the eval JSONs:
naturalness (eval_nat.py: WER, DNSMOS, speaker similarity, F0 range, pace, pauses; mean over seeds) and question
intonation (eval_q.py: final-F0 gap question minus statement, wins over avaz-5 per seed). Prints markdown and writes
eval/report_models.md.

python report_models.py
"""
import glob
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"


def main() -> None:
    nat, q = defaultdict(list), defaultdict(list)
    for f in glob.glob(str(EVAL / "nat_results_*_s*.json")):
        for name, row in json.loads(Path(f).read_text(encoding="utf-8")).items():
            nat[name].append(row)
    for f in glob.glob(str(EVAL / "q_results_*_avaz5_s*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for name, row in d.items():
            if name != "avaz5":
                q[name].append((row["q_minus_decl_st"], d["avaz5"]["q_minus_decl_st"], row["wer"], d["avaz5"]["wer"]))
    lines = ["| model | seeds | WER | bad lines | DNSMOS | SIG | spk sim | F0 range st | syl/s | pause | Q-gap vs avaz5 | Q wins |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in sorted(set(nat) | set(q), key=lambda n: (n != "avaz5", n)):
        rows = nat.get(name, [])

        def m(k):
            v = [r[k] for r in rows if k in r]
            return f"{st.mean(v):.3f}" if v else "-"
        qs = q.get(name, [])
        gap = f"{st.mean(a - b for a, b, _, _ in qs):+.2f}" if qs else "-"
        wins = f"{sum(a > b for a, b, _, _ in qs)}/{len(qs)}" if qs else "-"
        lines.append(f"| {name} | {len(rows)} | {m('wer')} | {m('wer_bad')} | {m('dnsmos')} | {m('dnsmos_sig')} | {m('spk_sim')} | "
                     f"{m('f0_range_st')} | {m('syl_per_s')} | {m('pause_ratio')} | {gap} | {wins} |")
    out = "\n".join(lines)
    (EVAL / "report_models.md").write_text(out + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
