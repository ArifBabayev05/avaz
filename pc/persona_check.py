"""Text-only multi-turn check of the live persona with the live agent's own prompt and Claude stream: prints each
reply and how it opens (variety of openers, first-sentence length). WSL, from tools/live-agent:
AZCALL_LIVE_LLM_PROVIDER=anthropic ... ~/azcall/venv/bin/python /mnt/c/.../persona_check.py"""
import os
import sys
import threading
import time

sys.path.insert(0, os.getcwd())
import server  # noqa: E402

CALLER = ["Salam, mən iki gün əvvəl telefon sifariş etmişdim, hələ gəlməyib.",
          "Sifariş nömrəsi yüz iyirmi üç dörd yüz əlli altıdır.",
          "Bəli, ünvan düzdür, Bakıdayam.",
          "Bəs bu telefonu hissə-hissə ödəmək olar?",
          "Yaxşı. Bəs zəmanət neçə ildir?",
          "Ay qardaş, artıq bezdim e, niyə bu qədər gecikir?",
          "Yaxşı, çox sağ olun, kömək etdiniz."]
history = []
for text in CALLER:
    history.append({"role": "user", "content": text})
    t0 = time.perf_counter()
    out = ""
    first = None
    for d in server.llm_stream(history, threading.Event()):
        if isinstance(d, tuple):
            continue
        first = first or time.perf_counter() - t0
        out += d
    history.append({"role": "assistant", "content": out})
    print(f"[{first:.2f}s] {text}\n   -> {out}\n")
