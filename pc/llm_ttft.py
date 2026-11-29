"""First-word latency of the live agent's brain candidates, with the live persona as system prompt (cached like the
agent does). Prints per model: first token and first speakable clause (>= 2 words + , . ? !) in seconds, and the reply.
WSL: ~/azcall/venv/bin/python llm_ttft.py [models...]"""
import re
import sys
import time
from pathlib import Path

import anthropic

KEY = (Path.home() / "azcall/demo/.anthropic-key").read_text().strip()
PERSONA = (Path.home() / "azcall/repo/tools/demo/persona.kontakt-open.az.txt").read_text(encoding="utf-8")
ASKS = ["Salam, mən iki gün əvvəl telefon sifariş etmişdim, hələ gəlməyib.",
        "Bəs bu telefonu hissə-hissə ödəmək olar? Neçə aylıq kredit var?",
        "Telefonun ekranı sınıb, zəmanət bunu ödəyir?",
        "Yaxşı, çox sağ olun, kömək etdiniz."]
models = sys.argv[1:] or ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
c = anthropic.Anthropic(api_key=KEY, max_retries=1)
for m in models:
    kw = dict(model=m, max_tokens=400, system=[{"type": "text", "text": PERSONA, "cache_control": {"type": "ephemeral"}}],
              output_config={"effort": "low"})
    betas = ["server-side-fallback-2026-07-01"]
    extra = {"fallbacks": "default"}
    if m.startswith("claude-haiku-5"):
        kw["thinking"] = {"type": "disabled"}
    elif m.startswith("claude-sonnet-5-5"):
        kw["thinking"] = {"type": "between_tools"}
    elif m.startswith("claude-opus-5"):
        betas.append("fast-mode-2026-02-01"); extra["speed"] = "fast"
    c.messages.create(model=m, max_tokens=1, system=kw["system"], messages=[{"role": "user", "content": "Salam"}])
    firsts, clauses = [], []
    for rep in range(2):
        for q in ASKS:
            t0 = time.perf_counter(); first = clause = None; text = ""
            with c.beta.messages.stream(**kw, messages=[{"role": "user", "content": q}], betas=betas, extra_body=extra) as s:
                for d in s.text_stream:
                    if d and first is None:
                        first = time.perf_counter() - t0
                    text += d
                    if clause is None and re.search(r"\S+\s+\S+.*?[,.?!]", text):
                        clause = time.perf_counter() - t0
            firsts.append(first or 0); clauses.append(clause or first or 0)
            if rep == 0:
                print(f"  {m} | {first:.2f}s | {clause or 0:.2f}s | {text[:110]!r}", flush=True)
    firsts.sort(); clauses.sort()
    print(f"{m}: first token median {firsts[len(firsts)//2]:.2f}s, first clause median {clauses[len(clauses)//2]:.2f}s, max {clauses[-1]:.2f}s", flush=True)
