"""Which checkpoint voices a non-owner reference best: from eval_nat.py --female results (female2, the Studio female
voice), the lowest mean WER among checkpoints whose pace stays human (<= 8.5 syl/s; Avaz-5 gabbles at 11+ with other
voices). Prints the checkpoint path; writes eval/female_choice.json."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT = {"avaz5": "models/avaz-5-s1250", "bos1": "models/ckpt-az-t3-bos1", "avaz6": "models/ckpt-avaz6",
        "avaz7": "models/ckpt-avaz7v3"}

rows = defaultdict(list)
for f in glob.glob(str(ROOT / "eval/nat_results_*-f*_s*.json")):
    for name, r in json.loads(Path(f).read_text(encoding="utf-8")).items():
        base = name.removesuffix("-f")
        if name.endswith("-f") and base in CKPT and "wer" in r:
            rows[base].append(r)
summary = {n: {"wer": round(st.mean(r["wer"] for r in rs), 3), "pace": round(st.mean(r.get("syl_per_s", 0) for r in rs), 2),
               "spk_sim": round(st.mean(r.get("spk_sim", 0) for r in rs), 3), "n": len(rs)} for n, rs in rows.items()}
ok = {n: s for n, s in summary.items() if s["pace"] <= 8.5} or summary
best = CKPT[min(ok, key=lambda n: ok[n]["wer"])] if ok else CKPT["avaz5"]
(ROOT / "eval/female_choice.json").write_text(json.dumps({"best": best, "runs": summary}, indent=1), encoding="utf-8")
print(json.dumps(summary), file=sys.stderr)
print(best)
