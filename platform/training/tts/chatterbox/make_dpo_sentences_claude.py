"""New Azerbaijani call-centre sentences for DPO candidate rounds, written by Claude (dpo_sentences_claude.txt is used up:
lines 1-300 by the Avaz-5 DPO kernel, 301-700 by DPO round b of Avaz-4.5).

The slips the owner hears ("hərf sürüşməsi") and the Claude slip judge found sit in long suffix chains (qəbulunun,
müddətə), loan words (kardioloq), numbers, names and fast clause joins, so every batch targets one such theme. Lines are
deduplicated against the existing files and kept to 6-22 words, Latin Azerbaijani script, numbers mostly as digits (the
TTS front-end az_tts_text reads them). Usage: make_dpo_sentences_claude.py --out dpo_sentences_claude2.txt [--per-theme 60]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "claude-opus-5-5"
HERE = Path(__file__).resolve().parent
THEMES = [
    "long words with 3-5 stacked suffixes (qəbulunuzun, müraciətinizdən, ödənişlərimizin, sənədlərinizi) in natural replies",
    "dative/locative/ablative endings that are easy to swallow at a word end (müddətə, filialda, kartınızdan, hesaba)",
    "medical clinic calls: doctors' specialities, tests, appointments, insurance coverage (kardioloq, endokrinoloq, analiz)",
    "bank calls: loans, cards, interest, limits, debts, IBAN-free account talk, amounts and dates as digits",
    "telecom calls: tariffs, internet packages, roaming, balance, SIM, gigabytes and minutes as digits",
    "e-commerce and delivery: orders, couriers, addresses in Baku districts and streets, time windows, returns",
    "people's names, surnames and patronymics in polite address (Leyla xanım, Rəşad bəy, Məmmədova Aygün Elçin qızı)",
    "foreign and brand words common in Baku speech (iPhone, Samsung, Wolt, Bolt, WhatsApp, online, kuryer, menecer)",
    "questions of every kind with natural question intonation, including tag questions and polite double questions",
    "empathetic and apologetic replies to an upset customer, with commas and short clauses joined quickly",
    "numbers: phone numbers, prices with qəpik, percentages, dates, times, order and contract numbers as digits",
    "words with ğ, x, q, ı, ö, ü clusters and vowel harmony traps (ağır, yığışdırmaq, öyrənmək, düzəlişlər, sığorta)",
    "government and utility services: ASAN xidmət, kommunal ödənişlər, qaz, işıq, su, sayğac, borc arayışı",
    "travel and hotel bookings: flights, check-in, baggage, transfer, room types, dates and prices",
    "short natural backchannels and transitions an operator says (Bəli, başa düşdüm; Bir dəqiqə gözləyin, yoxlayıram)",
]
SYSTEM = """You write natural spoken Azerbaijani (Latin script, Baku standard) for a text-to-speech test set of a call centre
voice. Write what a friendly, professional operator or a customer would really say on the phone: correct grammar and
spelling with ə ı ö ü ğ ş ç, natural word order, varied length (6-22 words), punctuation that matches speech (commas at
pauses, question marks). Numbers mostly as digits. No Cyrillic, no English sentences, no numbering or quotes, no
duplicates. Each line one utterance."""
SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
          "required": ["lines"], "additionalProperties": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-theme", type=int, default=60)
    ap.add_argument("--key-file", default="~/AzCallLocal/demo/.anthropic-key")
    a = ap.parse_args()
    import anthropic  # noqa: PLC0415

    key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or Path(a.key_file).expanduser().read_text().strip()
    c = anthropic.Anthropic(api_key=key, max_retries=5)
    seen = set()
    for f in ("dpo_sentences_claude.txt",):
        for l in open(HERE / f, encoding="utf-8"):
            seen.add(re.sub(r"\W+", " ", l.lower()).strip())

    def one(theme: str) -> list[str]:
        msg = c.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, messages=[{"role": "user", "content":
                                f"Theme: {theme}.\nWrite {a.per_theme} different lines."}],
                                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}})
        return json.loads(next(b.text for b in msg.content if b.type == "text"))["lines"]

    with ThreadPoolExecutor(8) as ex:
        batches = list(ex.map(one, THEMES))
    out = []
    for lines in batches:
        for l in lines:
            l = " ".join(l.split())
            k = re.sub(r"\W+", " ", l.lower()).strip()
            if not l or k in seen or re.search(r"[Ѐ-ӿ]", l) or not 6 <= len(l.split()) <= 22:
                continue
            seen.add(k)
            out.append(l)
    Path(a.out).write_text("".join(f"{l}\n" for l in out), encoding="utf-8")
    print(len(out), "lines ->", a.out)


if __name__ == "__main__":
    main()
