"""Claude as the judge of real reading slips in TTS candidates (gen_candidates.py output), for cleaner DPO pairs.

The STT-proxy WER mixes two things: words the voice really misread / skipped / added / garbled (what the owner hears as
"hərf sürüşməsi") and differences the ASR invents (spelling variants, digits vs words, Latin brand spellings, compounds
split or merged, ı/i at a word start, a dropped filler). Per sentence, Claude sees the intended text and every take's ASR
hypothesis and counts only the differences that point at an audible error of the voice. build_pm_pairs.py --judged then
ranks takes by that count (slip_rate = slips / words) instead of the raw WER.
Takes with WER 0 are not sent (slips 0). Rows: {"ref", "sid", "seed", "slips", "slip_rate", "why"} in --out (appended,
resumable). Usage: judge_slips_claude.py --candidates DIR/candidates.jsonl --out DIR/judged.jsonl [--workers 8]
Key: ANTHROPIC_API_KEY or --key-file (~/AzCallLocal/demo/.anthropic-key).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "claude-opus-5-5"
SYSTEM = """You judge Azerbaijani text-to-speech takes. For one intended sentence you get the ASR transcript of several
synthesized takes. The ASR is good but not perfect, so a difference between the intended text and a transcript is either
(a) a REAL slip of the voice: a word misread so that it sounds different (wrong/swapped/missing vowel or consonant, e.g.
"aldım" -> "aldın", "kredit" -> "kredi", "ödəniş" -> "ödəmiş"), a skipped word, an added or repeated word, garbled
speech, a number read wrongly; or
(b) an ASR artefact with no audible error: spelling variants of the same sound, digits vs words for the same number
("15" vs "on beş"), Latin brand/foreign word spellings (iPhone/ayfon), compounds split or merged, letter case,
punctuation, ı/i or e/ə confusions that ASR typically makes on otherwise correct words, a filler like "hə".
Count only (a), one per affected intended word (a skipped 3-word phrase = 3). When unsure, count it if the transcript
word would sound clearly different from the intended word. Return every take."""
SCHEMA = {"type": "object", "properties": {"takes": {"type": "array", "items": {"type": "object", "properties": {
    "seed": {"type": "integer"}, "slips": {"type": "integer"}, "why": {"type": "string"}},
    "required": ["seed", "slips", "why"], "additionalProperties": False}}},
    "required": ["takes"], "additionalProperties": False}


def client(key_file: str | None):
    import anthropic  # noqa: PLC0415

    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key and key_file and Path(key_file).expanduser().exists():
        key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    headers = {}
    ws = Path(str(Path(key_file).expanduser()) + ".workspace") if key_file else None
    if ws is not None and ws.exists():
        headers["anthropic-workspace-id"] = ws.read_text().strip()
    return anthropic.Anthropic(api_key=key or None, max_retries=5, default_headers=headers or None)


def judge(c, text: str, takes: list[dict]) -> dict[int, dict]:
    user = f"Intended: {text}\n" + "\n".join(f"take seed={t['seed']}: {t.get('hyp') or '(nothing recognised)'}" for t in takes)
    msg = c.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM, messages=[{"role": "user", "content": user}],
                            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}})
    body = next((b.text for b in msg.content if b.type == "text"), "{}")
    return {int(x["seed"]): x for x in json.loads(body).get("takes", [])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--key-file", default="~/AzCallLocal/demo/.anthropic-key")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.candidates, encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for r in rows:
        if r.get("hyp") is not None and r.get("wer") is not None:
            by[(r["ref"], r["sid"])].append(r)
    out = Path(a.out)
    done = set()
    if out.exists():
        for l in open(out, encoding="utf-8"):
            if l.strip():
                j = json.loads(l)
                done.add((j["ref"], j["sid"], j["seed"]))
    c = client(a.key_file)
    lock = threading.Lock()
    stats = {"sentences": 0, "sent": 0, "errors": 0}

    def write(recs):
        with lock, open(out, "a", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def one(key):
        ref, sid = key
        rs = [r for r in by[key] if (ref, sid, r["seed"]) not in done]
        if not rs:
            return
        n_words = max(1, len(rs[0]["text"].split()))
        zero = [r for r in rs if r["wer"] == 0]
        rest = [r for r in rs if r["wer"] > 0]
        recs = [{"ref": ref, "sid": sid, "seed": r["seed"], "slips": 0, "slip_rate": 0.0, "why": "wer 0"} for r in zero]
        if rest:
            try:
                j = judge(c, rs[0]["text"], rest)
                stats["sent"] += 1
            except Exception as exc:  # noqa: BLE001 - one failed sentence keeps its raw WER
                stats["errors"] += 1
                print("judge failed", sid, type(exc).__name__, str(exc)[:200], flush=True)
                j = None
            if j is not None:
                for r in rest:
                    x = j.get(int(r["seed"]))
                    if x is not None:
                        s = max(0, int(x["slips"]))
                        recs.append({"ref": ref, "sid": sid, "seed": r["seed"], "slips": s,
                                     "slip_rate": round(min(1.0, s / n_words), 4), "why": x["why"][:300]})
        write(recs)
        stats["sentences"] += 1
        if stats["sentences"] % 25 == 0:
            print(stats, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, sorted(by)))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
