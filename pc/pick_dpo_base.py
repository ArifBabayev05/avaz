"""Which checkpoint does the next owner-taste DPO round start from? The round-1 model (ckpt-avaz5dpo) when, over the
naturalness eval seeds, its word errors are not worse than avaz-5's (mean WER + 0.01, bad lines + 1) and it pauses at
least as much (the owner's blind A/B preferred takes with more pauses and fewer word errors); otherwise avaz-5.
Prints the chosen path and writes it to train/dpo2_base.txt."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE, DPO = "models\\avaz-5-s1250", "models\\ckpt-avaz5dpo"


def main() -> None:
    rows = []
    for seed in (0, 1):
        f = ROOT / f"eval/nat_results_avaz5dpo_avaz5_s{seed}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            rows.append((d["avaz5dpo"], d["avaz5"]))
    choice, why = BASE, "no round-1 eval"
    if rows:
        mean = lambda i, k: sum(r[i][k] for r in rows) / len(rows)  # noqa: E731
        wer_ok = mean(0, "wer") <= mean(1, "wer") + 0.01 and mean(0, "wer_bad") <= mean(1, "wer_bad") + 1
        pause_ok = mean(0, "pause_ratio") >= mean(1, "pause_ratio")
        why = (f"dpo wer {mean(0, 'wer'):.3f} bad {mean(0, 'wer_bad'):.1f} pause {mean(0, 'pause_ratio'):.3f} | "
               f"avaz5 wer {mean(1, 'wer'):.3f} bad {mean(1, 'wer_bad'):.1f} pause {mean(1, 'pause_ratio'):.3f}")
        if wer_ok and pause_ok:
            choice = DPO
    (ROOT / "train/dpo2_base.txt").write_text(choice, encoding="utf-8")
    print(f"base: {choice} ({why})")
    sys.exit(0)


if __name__ == "__main__":
    main()
