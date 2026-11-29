"""Restore punctuation and casing of pseudo-labelled Azerbaijani clips with Claude (Message Batches API, 50 % price).

The ASR labels (label_gpu.py) carry the words but almost no punctuation; TTS learns pauses and intonation from punctuation
and is prompted with punctuated text at inference. Claude may ONLY add/remove punctuation and change letter case - every
returned line is checked: its word sequence (lower-cased, punctuation stripped) must equal the original's, otherwise the
original text is kept. Consecutive clips of one episode go together (40 per request) so sentence boundaries are seen.

Usage:
  punctuate_batch.py submit  --manifest all.jsonl --state state.json [--limit-requests N] [--sync N]
  punctuate_batch.py collect --state state.json --out punct.jsonl
  punctuate_batch.py run     --manifest all.jsonl --out punct.jsonl [--workers 8]   (no batch: standard API, 2x price,
                             resumable; used when a batch sat 9 h with 0 of 659 requests done, 2026-10-16)
Key: ANTHROPIC_API_KEY or --key-file (~/AzCallLocal/demo/.anthropic-key).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

MODEL = os.environ.get("AZCALL_PUNCT_MODEL", "claude-opus-5-5")  # sonnet-5-5 for the bulk: ~60 % of the Opus price
GROUP = 40
SYSTEM = """You restore punctuation and capitalisation in Azerbaijani speech transcripts (Latin script) from a podcast.
Each input line is one consecutive audio clip of the same conversation, numbered "N| text".
Rules:
- Return every line with the same number. Do NOT add, remove, reorder, merge, split, translate or correct any word, and do not
  change any letter except its case. Keep fillers (hə, yəni, ee), repetitions, dialect forms, Russian/English words and
  numbers (digits stay digits) exactly as given.
- Add natural punctuation: full stops, commas, question marks, exclamation marks, and an ellipsis (...) where a line
  trails off. A line may end without a full stop if the sentence clearly continues in the next line.
- Capitalise sentence starts and proper names (Bakı, Azərbaycan, people's names); lower-case other words.
- Use Azerbaijani letters ə ı ö ü ğ ş ç with Latin script only; never Cyrillic."""
SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "text": {"type": "string"}}, "required": ["n", "text"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False}

_WORD = re.compile(r"[^\wəıöüğşçƏIİÖÜĞŞÇ]+", re.UNICODE)


def words(text: str) -> list[str]:
    t = text.replace("İ", "i").replace("I", "ı").lower()
    return [w for w in _WORD.split(t) if w]


def client(key_file: str | None):
    import anthropic  # noqa: PLC0415

    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key and key_file:
        key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    return anthropic.Anthropic(api_key=key or None, max_retries=3)


def groups(manifest: Path) -> list[list[dict]]:
    by_media: dict[str, list[dict]] = defaultdict(list)
    for line in open(manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            by_media[r["media"]].append(r)
    out = []
    for media in sorted(by_media):
        rows = sorted(by_media[media], key=lambda r: r["audio"])
        out += [rows[i:i + GROUP] for i in range(0, len(rows), GROUP)]
    return out


def params(rows: list[dict]) -> dict:
    user = "\n".join(f"{i + 1}| {' '.join(r['text'].split())}" for i, r in enumerate(rows))
    return {"model": MODEL, "max_tokens": 16000, "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}}


def accept(rows: list[dict], message) -> dict[str, str]:
    """{audio: punctuated text} for the lines whose words are unchanged."""
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        lines = {int(x["n"]): x["text"] for x in json.loads(text)["lines"]}
    except (ValueError, KeyError, TypeError):
        return {}
    out = {}
    for i, r in enumerate(rows):
        new = " ".join(str(lines.get(i + 1, "")).split())
        if new and words(new) == words(r["text"]) and not re.search(r"[Ѐ-ӿ]", new):
            out[r["audio"]] = new
    return out


def run_sync(c, manifest: Path, out: Path, workers: int) -> None:
    import threading  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    done = set()
    if out.exists():
        done = {json.loads(l)["audio"] for l in open(out, encoding="utf-8") if l.strip()}
    gs = [g for g in groups(manifest) if not all(r["audio"] in done for r in g)]
    lock = threading.Lock()
    stats = {"groups": 0, "accepted": 0, "lines": 0, "in": 0, "out": 0, "errors": 0}

    def one(g):
        try:
            msg = c.messages.create(**params(g))
        except Exception as exc:  # noqa: BLE001 - a failed group keeps its raw text
            stats["errors"] += 1
            print("group failed:", type(exc).__name__, str(exc)[:150], flush=True)
            return
        ok = accept(g, msg)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                for audio, text in ok.items():
                    f.write(json.dumps({"audio": audio, "text": text}, ensure_ascii=False) + "\n")
            stats["groups"] += 1; stats["accepted"] += len(ok); stats["lines"] += len(g)
            stats["in"] += msg.usage.input_tokens; stats["out"] += msg.usage.output_tokens
            if stats["groups"] % 25 == 0:
                print(time.strftime("%H:%M"), stats, flush=True)

    print(len(gs), "groups to do", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, gs))
    print(json.dumps(stats))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["submit", "collect", "run"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--manifest")
    ap.add_argument("--state")
    ap.add_argument("--out")
    ap.add_argument("--key-file", default="~/AzCallLocal/demo/.anthropic-key")
    ap.add_argument("--limit-requests", type=int, default=0)
    ap.add_argument("--sync", type=int, default=0, help="run N groups synchronously and print a sample (prompt check)")
    a = ap.parse_args()
    c = client(a.key_file)
    if a.cmd == "run":
        run_sync(c, Path(a.manifest), Path(a.out), a.workers)
        return
    state_path = Path(a.state)
    if a.cmd == "submit":
        gs = groups(Path(a.manifest))
        if a.limit_requests:
            gs = gs[: a.limit_requests]
        if a.sync:
            for g in gs[: a.sync]:
                t = time.time()
                msg = c.messages.create(**params(g))
                ok = accept(g, msg)
                print(f"{len(ok)}/{len(g)} lines accepted, {time.time() - t:.0f} s, usage in={msg.usage.input_tokens} out={msg.usage.output_tokens}")
                for r in g[:6]:
                    print("  -", r["text"][:90], "\n  +", ok.get(r["audio"], "(kept)")[:90])
            return
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming  # noqa: PLC0415
        from anthropic.types.messages.batch_create_params import Request  # noqa: PLC0415

        reqs = [Request(custom_id=f"g{i:05d}", params=MessageCreateParamsNonStreaming(**params(g))) for i, g in enumerate(gs)]
        batch = c.messages.batches.create(requests=reqs)
        state_path.write_text(json.dumps({"batch_id": batch.id, "manifest": str(Path(a.manifest).resolve()), "groups": len(gs),
                                          "limit_requests": a.limit_requests}, indent=1))
        print("batch", batch.id, "requests", len(reqs))
        return
    st = json.loads(state_path.read_text())
    gs = groups(Path(st["manifest"]))
    if st.get("limit_requests"):
        gs = gs[: st["limit_requests"]]
    while True:
        b = c.messages.batches.retrieve(st["batch_id"])
        if b.processing_status == "ended":
            break
        print(time.strftime("%H:%M"), b.processing_status, b.request_counts, flush=True)
        time.sleep(60)
    done: dict[str, str] = {}
    usage = [0, 0]
    for res in c.messages.batches.results(st["batch_id"]):
        if res.result.type != "succeeded":
            continue
        g = gs[int(res.custom_id[1:])]
        done.update(accept(g, res.result.message))
        usage[0] += res.result.message.usage.input_tokens
        usage[1] += res.result.message.usage.output_tokens
    with open(a.out, "w", encoding="utf-8") as f:
        for audio, text in done.items():
            f.write(json.dumps({"audio": audio, "text": text}, ensure_ascii=False) + "\n")
    total = sum(len(g) for g in gs)
    print(json.dumps({"accepted": len(done), "clips": total, "input_tokens": usage[0], "output_tokens": usage[1]}))


if __name__ == "__main__":
    sys.exit(main())
