"""Claude-judged reading slips for eval-suite runs (work/tts-eval/suite/<name>/report.json): a cleaner companion to the
suite's STT WER, which also counts ASR artefacts (digits vs words, brand spellings, compounds, ı/i). Per sentence, all
given systems' ASR transcripts go to Claude together (training/tts/chatterbox/judge_slips_claude.py prompt), so every
system is judged by the same standard. Cached per (text, hyp) in work/tts-eval/suite/claude_slips_cache.json.
Usage: judge_suite_claude.py NAME [NAME ...]  -> table: slips / words per set (test, dialogue, long) and total.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/tts/chatterbox"))
from judge_slips_claude import client, judge  # noqa: E402

SUITE = ROOT / "work/tts-eval/suite"
CACHE = SUITE / "claude_slips_cache.json"


def main() -> None:
    names = sys.argv[1:]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rows = {}  # (set, text) -> {name: hyp}
    for n in names:
        rep = json.loads((SUITE / n / "report.json").read_text())
        for s in ("test", "dialogue", "long"):
            for r in rep["sets"][s]["rows"]:
                rows.setdefault((s, r["text"]), {})[n] = r.get("hyp") or ""
    c = client("~/AzCallLocal/demo/.anthropic-key")

    def one(item):
        (s, text), hyps = item
        todo = {n: h for n, h in hyps.items() if f"{text}\t{h}" not in cache}
        if not todo:
            return
        takes = [{"seed": i, "hyp": h} for i, (n, h) in enumerate(todo.items())]
        res = judge(c, text, takes)
        for i, (n, h) in enumerate(todo.items()):
            if i in res:
                cache[f"{text}\t{h}"] = {"slips": int(res[i]["slips"]), "why": res[i]["why"]}

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, rows.items()))
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
    print(f"| system | test | dialogue | long | total slips / words |")
    print("|---|---|---|---|---|")
    for n in names:
        cells, tot_s, tot_w = [], 0, 0
        for s in ("test", "dialogue", "long"):
            sl = w = 0
            for (ss, text), hyps in rows.items():
                if ss != s or n not in hyps:
                    continue
                j = cache.get(f"{text}\t{hyps[n]}")
                sl += j["slips"] if j else 0
                w += len(text.split())
            cells.append(f"{sl}/{w} ({sl / max(w, 1):.1%})")
            tot_s += sl; tot_w += w
        print(f"| {n} | {' | '.join(cells)} | {tot_s}/{tot_w} ({tot_s / max(tot_w, 1):.1%}) |")


if __name__ == "__main__":
    main()
