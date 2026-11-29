"""Owner recording script v2 (NATURALNESS_ROADMAP 3.3): ~450 lines for the owner's studio session, written by Claude.

Groups: statement/question minimal pairs (DECL + Q_YN, same words), Q_WH with the question word at the start, middle
and end, Q_ALT / Q_TAG / Q_ECHO, 2-3 sentence call-centre replies, and warm/empathetic lines. No text of the held-out
question_eval_v1.jsonl test set may appear here. Output: tools/voice-recorder/owner_voice_prompts_v2.json
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "project/platform/tools/voice-recorder/owner_voice_prompts_v2.json"
TEST = ROOT / "train/AzCallLocal/question-lab/question-sft-owner-v3/bundle/question_eval_v1.jsonl"

SYSTEM = """You write a studio recording script for one native Azerbaijani (Baku) male speaker who is the voice of a call-centre
assistant. Output only what the JSON schema asks for. Every "text" is natural spoken North Azerbaijani in Latin script,
correct spelling and vowel harmony, the way a polite Baku operator really talks (siz form, "bəli", "aydındır" where natural),
no Turkish or Russian forms, no English, no abbreviations, numbers written as words, 4-22 words. "context" is a one-sentence
Azerbaijani stage direction for the reader (situation and intent), never spoken. Vary topics: bank, clinic, delivery,
telecom, address and dates, retail, everyday life."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"group": {"type": "string"}, "type": {"type": "string", "enum": [
        "DECL", "Q_YN", "Q_WH", "Q_ALT", "Q_TAG", "Q_ECHO", "REPLY", "WARM"]}, "text": {"type": "string"},
        "context": {"type": "string"}}, "required": ["group", "type", "text", "context"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

ASKS = [
    ("pairs", "60 minimal pairs = 120 items. Each pair shares a group id like 'pair-<topic>-<n>': one DECL (a statement told "
              "to the caller) and one Q_YN with exactly the same words, only the final punctuation differs. Contexts must make "
              "the difference clear (telling vs genuinely asking)."),
    ("pairs2", "60 more minimal pairs = 120 items, different topics and sentence shapes from typical ones (longer sentences, "
               "negatives, past and future tense, polite requests). Group ids 'pair2-<topic>-<n>'."),
    ("wh", "75 Q_WH questions: 25 with the question word at the start, 25 in the middle, 25 near the end "
           "(nə vaxt, harada, niyə, necə, kim, hansı, neçə, nə qədər, haradan). Group ids 'wh-<position>-<n>'."),
    ("alt", "30 Q_ALT (choice questions with 'yoxsa'), 20 Q_TAG (statement + 'deyilmi?' / 'elə deyil?'), 20 Q_ECHO "
            "(surprised re-asking of what the caller said). Group ids 'alt-<n>', 'tag-<n>', 'echo-<n>'."),
    ("reply", "60 REPLY items: 2-3 short sentences an operator says in one turn (acknowledge, inform, one follow-up question), "
              "and 30 WARM items: empathy, apology, good news, gratitude, said warmly but not theatrically. "
              "Group ids 'reply-<topic>-<n>' and 'warm-<n>'."),
]


def main():
    c = anthropic.Anthropic(api_key=(ROOT / "secrets/anthropic.key").read_text().strip())
    test = {json.loads(x)["text"].strip().lower() for x in TEST.read_text(encoding="utf-8").splitlines() if x.strip()}
    items, seen = [], set()
    for key, ask in ASKS:
        with c.messages.stream(model="claude-opus-5-5", max_tokens=32000, system=SYSTEM,
                               messages=[{"role": "user", "content": ask}],
                               output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}}) as s:
            r = s.get_final_message()
        got = json.loads(next(b.text for b in r.content if b.type == "text"))["items"]
        kept = 0
        for it in got:
            t = re.sub(r"\s+", " ", it["text"]).strip()
            if t.lower() in test or t.lower() in seen:
                continue
            seen.add(t.lower())
            items.append({**it, "text": t})
            kept += 1
        print(key, "got", len(got), "kept", kept, "out tokens", r.usage.output_tokens, flush=True)
    prompts = []
    for n, it in enumerate(items, 1):
        h = int(hashlib.sha256(it["group"].encode()).hexdigest(), 16)
        prompts.append({"id": f"ov2-{n:03d}", "group": it["group"], "type": it["type"],
                        "split": "validation" if h % 10 == 0 else "train", "text": it["text"], "context": it["context"]})
    spec = {"version": "owner-voice-v2",
            "instructions": "Yalnız böyük hərflərlə göstərilən mətni oxuyun, kontekst səsləndirilmir. Adi telefon söhbətində "
                            "necə deyərdinizsə elə danışın: sakit, isti, təbii tempdə. Sual sonunu süni qaldırmayın, "
                            "cüt cümlələrdə fərqi yalnız mənadan gələn intonasiya ilə verin. Səhv olsa yenidən yazın.",
            "prompts": prompts}
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(prompts), Counter(p["type"] for p in prompts), OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
