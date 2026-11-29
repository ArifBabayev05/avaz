"""Role accuracy of tools/demo/calls.py on labelled dialogues (no model other than the local STT + ECAPA).

Label file next to each audio: <name>.json = [{"start": s, "role": "operator"|"customer", "text": ...}, ...] (the
format of work/stereo-test). A labelled utterance runs from its start to the next one's start. It counts as correct
when the predicted turns that overlap it give the same role for most of its time; "flagged" = the overlapping turns were
marked uncertain (role_certain false), so a wrong-but-flagged utterance is an honest miss.

Usage: work/venvs/local-ai/bin/python tools/demo/eval_roles.py ~/AzCallLocal/demo/testdata/*.wav [--json out.json]
(label: the .wav name with .stereo/.mono stripped + .json)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calls  # noqa: E402


def label_path(audio: Path) -> Path:
    return audio.with_name(re.sub(r"\.(stereo|mono)$", "", audio.stem) + ".json")


def score(result: dict, labels: list[dict]) -> dict:
    dur = result["audio"]["duration_s"]
    turns = result["turns"]
    rows = []
    for i, lab in enumerate(labels):
        s = lab["start"]
        e = labels[i + 1]["start"] if i + 1 < len(labels) else dur
        votes: dict[str | None, float] = {}
        flagged = False
        for t in turns:
            ov = min(e, t["end"]) - max(s, t["start"])
            if ov > 0:
                votes[t.get("role")] = votes.get(t.get("role"), 0.0) + ov
                flagged |= not t.get("role_certain", False)
        pred = max(votes, key=votes.get) if votes else None
        rows.append({"start": s, "truth": lab["role"], "pred": pred, "ok": pred == lab["role"], "flagged": flagged})
    n = len(rows)
    wrong = [r for r in rows if not r["ok"]]
    return {"utterances": n, "correct": n - len(wrong), "accuracy": round((n - len(wrong)) / max(n, 1), 3),
            "wrong": len(wrong), "wrong_flagged": sum(r["flagged"] for r in wrong),
            "right_flagged": sum(r["flagged"] for r in rows if r["ok"]), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--json")
    args = ap.parse_args()
    report = []
    for a in map(Path, args.audio):
        labels = json.loads(label_path(a).read_text(encoding="utf-8"))
        t = time.time()
        res = calls.process(a, "call")
        sc = score(res, labels)
        sc.update(file=a.name, kind=res["audio"]["kind"], duration_s=res["audio"]["duration_s"], speakers=res["speakers"],
                  strength=res["roles"]["strength"], wall_s=round(time.time() - t, 1), timings=res["timings"])
        report.append(sc)
        print(f"{a.name:32s} {sc['kind']:6s} spk={sc['speakers']} decision={sc['strength']:6s} "
              f"acc={sc['correct']}/{sc['utterances']} wrong_flagged={sc['wrong_flagged']}/{sc['wrong']} "
              f"right_flagged={sc['right_flagged']} wall={sc['wall_s']}s audio={sc['duration_s']}s", flush=True)
    for kind in ("stereo", "mono"):
        rs = [r for r in report if r["kind"] == kind]
        if rs:
            c, n = sum(r["correct"] for r in rs), sum(r["utterances"] for r in rs)
            w, wf = sum(r["wrong"] for r in rs), sum(r["wrong_flagged"] for r in rs)
            print(f"TOTAL {kind}: {c}/{n} = {c / max(n, 1):.3f}; wrong flagged {wf}/{w}; "
                  f"right but flagged {sum(r['right_flagged'] for r in rs)}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
