"""Summarise audio-grounded fusion runs on a DEV packet: dev_score.py numbers, latency and output anomalies.

For every dump in the run directory it reports words %, numbers %, clips scored, mean request seconds and
odd outputs: empty text, JSON-wrapped answers ({"transcript": ...}), line breaks, soft hyphens, and text
without a single 'ə' (usually a Turkish spelling). Dumps with JSON or line-break answers are also scored
after unwrapping (<name>.cleaned.json) so the cost of the formatting alone is visible. Per-clip word
errors against the baseline dump go to report.json for later inspection.
Usage: audio_fusion_report.py <packet_dir> <run_dir> [--baseline baseline-text]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import jiwer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dev_score import norm  # noqa: E402

SCORE_LINE = re.compile(r"\s*([\d.]+)%\s+\((\d+)/(\d+), (\d+) clips\)\s+numbers\s+([\d.]+)% \((\d+)/(\d+)\)\s+(\S+)")


def clean(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            values = [v for v in json.loads(stripped).values() if isinstance(v, str)]
            stripped = " ".join(values)
        except ValueError:
            stripped = re.sub(r'^\{\s*"[^"]*"\s*:\s*"|"\s*\}$', "", stripped)
    return re.sub(r"\s+", " ", stripped.replace("­", "")).strip()


def anomalies(dump: dict) -> dict:
    texts = {k: v["text"] for k, v in dump.items()}
    return {
        "empty": sorted(k for k, t in texts.items() if not t.strip()),
        "json_wrapped": sorted(k for k, t in texts.items() if t.lstrip().startswith("{")),
        "multiline": sorted(k for k, t in texts.items() if "\n" in t.strip()),
        "soft_hyphen": sorted(k for k, t in texts.items() if "­" in t),
        "no_schwa": sorted(k for k, t in texts.items() if len(t.split()) >= 8 and "ə" not in t.lower()),
        "cyrillic": sorted(k for k, t in texts.items() if re.search(r"[Ѐ-ӿ]", t)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet")
    parser.add_argument("run_dir")
    parser.add_argument("--baseline", default="baseline-text")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    dumps = {p.stem: json.loads(p.read_text()) for p in sorted(run_dir.glob("*.json"))
             if not p.stem.endswith(".cleaned") and p.stem != "report"}
    for name in list(dumps):
        flags = anomalies(dumps[name])
        if flags["json_wrapped"] or flags["multiline"] or flags["soft_hyphen"]:
            cleaned = {k: {**v, "text": clean(v["text"])} for k, v in dumps[name].items()}
            (run_dir / f"{name}.cleaned.json").write_text(json.dumps(cleaned, ensure_ascii=False, indent=1))
            dumps[f"{name}.cleaned"] = cleaned
    paths = [str(run_dir / f"{name}.json") for name in dumps]
    scored = subprocess.run([sys.executable, str(HERE / "dev_score.py"), args.packet, *paths],
                            check=True, capture_output=True, text=True).stdout
    scores = {}
    for line in scored.splitlines():
        match = SCORE_LINE.match(line)
        if match:
            words, errors, total, clips, numbers, nerr, ntotal, name = match.groups()
            scores[name] = {"words_pct": float(words), "word_errors": int(errors), "words": int(total),
                            "clips": int(clips), "numbers_pct": float(numbers), "number_errors": int(nerr),
                            "numbers": int(ntotal)}

    gold_dir = next((Path(args.packet) / "gold" / "drafts").iterdir())
    refs = {}
    for path in gold_dir.glob("call_*.json"):
        segments = json.loads(path.read_text())["segments"]
        refs[path.stem] = norm(re.sub(r"\bnote:.*", " ", " ".join(s.get("text", "") for s in segments
                                                                  if not s.get("unintelligible"))))
    per_clip = {}
    for name, dump in dumps.items():
        for call_id, item in dump.items():
            if refs.get(call_id):
                out = jiwer.process_words(refs[call_id], norm(item["text"]) or "<empty>")
                per_clip.setdefault(call_id, {"ref_words": len(refs[call_id].split())})[name] = (
                    out.substitutions + out.deletions + out.insertions)

    report = {}
    for name, dump in dumps.items():
        secs = [v["sec"] for v in dump.values() if isinstance(v.get("sec"), (int, float))]
        report[name] = {**scores.get(name, {}), "calls": len(dump),
                        "mean_sec": round(sum(secs) / len(secs), 2) if secs else None,
                        "anomalies": {k: v for k, v in anomalies(dump).items() if v}}
    (run_dir / "report.json").write_text(json.dumps({"variants": report, "per_clip_word_errors": per_clip},
                                                    ensure_ascii=False, indent=1))
    print(f"{'variant':38} {'words%':>7} {'nums%':>7} {'clips':>5} {'sec':>6}  anomalies")
    for name, row in report.items():
        flags = ", ".join(f"{k}={len(v)}" for k, v in row["anomalies"].items()) or "-"
        print(f"{name:38} {row.get('words_pct', float('nan')):7.2f} {row.get('numbers_pct', float('nan')):7.2f} "
              f"{row.get('clips', 0):5d} {row['mean_sec'] if row['mean_sec'] is not None else float('nan'):6.2f}  {flags}")
    base = args.baseline
    if base in dumps:
        print(f"\nper-clip word errors vs {base} (clip: ref_words | variant: errors, delta)")
        for call_id in sorted(per_clip):
            row = per_clip[call_id]
            deltas = " ".join(f"{n}:{row[n]}({row[n] - row[base]:+d})" for n in dumps
                              if n != base and n in row and not n.endswith(".cleaned"))
            print(f"{call_id}: {row['ref_words']:3d} | base {row.get(base, '?')} | {deltas}")


if __name__ == "__main__":
    main()
