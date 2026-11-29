"""Distillation data for a local Azerbaijani voice-agent LLM: Claude writes natural spoken call-center dialogues.

Each request asks for K dialogues of one domain/scenario family; the assistant turns follow the voice rules of the
live agent (spoken register, short turns, one question per turn, numbers as digits, no markdown). The output trains a
small open model (LoRA) that then runs locally, so the product does not depend on a paid LLM at serving time.

Usage:
  python gen_dialogues.py pilot --n 2          # synchronous, prints the dialogues (cheap sanity check)
  python gen_dialogues.py submit --requests 600 # Message Batches API (50% price)
  python gen_dialogues.py collect               # writes data/dialogues.jsonl from finished batches
"""
import argparse
import json
import random
import sys
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
MODEL = "claude-opus-5-5"
K = 5  # dialogues per request

DOMAINS = {
    "retail": ("elektronika və məişət texnikası mağazası", [
        "sifarişin statusu və gecikən çatdırılma", "hissəli ödəniş şərtləri soruşulur", "zəmanət çərçivəsində təmir",
        "malın qaytarılması və ya dəyişdirilməsi", "endirim kampaniyası haqqında sual", "quraşdırma xidmətinin vaxtı",
        "kuryerin ünvanı tapa bilməməsi", "telefon modellərinin müqayisəsi", "əsəbi müştəri: səhv rəng gəlib"]),
    "bank": ("bank çağrı mərkəzi", [
        "kartın itməsi və bloklanması", "kredit ödənişi gecikib", "kart hesabından şübhəli əməliyyat",
        "əmanət faizləri soruşulur", "nağdsız ödəniş alınmayıb", "kredit kartının limiti", "pul köçürməsi çatmayıb"]),
    "telecom": ("mobil operator", [
        "internet paketi bitib", "nömrənin başqa operatora keçirilməsi", "rouminq xərcləri",
        "evdə internet zəif işləyir", "balansdan pul yoxa çıxıb", "yeni tarif seçimi"]),
    "clinic": ("özəl klinika qeydiyyatı", [
        "həkim qəbuluna yazılmaq", "analiz nəticələrinin vaxtı", "qəbulun vaxtını dəyişmək",
        "uşaq həkimi lazımdır, təcili deyil", "qiymətlər soruşulur"]),
    "courier": ("kuryer və poçt xidməti", [
        "bağlama harada qalıb", "ünvanı dəyişmək", "xaricdən gələn bağlamanın gömrüyü", "kuryer gəlməyib"]),
    "utility": ("kommunal xidmətlər", [
        "işıq kəsilib", "su sayğacının oxunması", "qaz borcu yoxlanılır", "fakturada səhv məbləğ"]),
    "travel": ("aviabilet və turizm agentliyi", [
        "uçuşun vaxtı dəyişib", "baqaj normaları", "biletin qaytarılması", "otel bronunun dəqiqləşdirilməsi"]),
    "restaurant": ("restoran və yemək çatdırılması", [
        "masa sifarişi", "sifariş gecikir", "yeməkdə səhv", "menyu və allergiya sualı"]),
    "general": ("ümumi səsli köməkçi (Avaz)", [
        "gündəlik söhbət, hava və əhval", "Azərbaycan mətbəxi haqqında sual", "Bakıda gəzməli yerlər",
        "sözün mənasını soruşmaq", "zarafatcıl həmsöhbət", "sadə riyazi hesab", "tövsiyə istəmək: kitab və ya film"]),
}
CALLERS = [
    "nəzakətli orta yaşlı kişi", "tələskən gənc qız", "yaşlı qadın, bir az eşitmir, sualı təkrarlayır",
    "əsəbi müştəri, sonra sakitləşir", "rus sözləri qarışdıran bakılı (zakaz, dastavka, skidka, rassroçka)",
    "kənd şivəsi ilə danışan kişi", "çox qısa cavab verən, az danışan adam", "uzun-uzun danışan, mövzudan yayınan adam",
    "danışıqda STT səhvləri olan mətn (bəzi sözlər səhv eşidilib)", "zarafatcıl, səmimi gənc oğlan",
]

GEN_SYSTEM = """You write training data for an Azerbaijani voice agent. Output only what the JSON schema asks for.

Each dialogue is a realistic PHONE call in Azerbaijani (Latin script, North Azerbaijani, Baku speech register). The
"assistant" is the company's virtual operator named Avaz; the "user" is the caller. Everything the assistant says is
spoken aloud by a TTS voice, so its turns must obey these rules exactly:
- Natural spoken Azerbaijani, warm and calm, "siz" form. Everyday words: "bəli", "hə", "aydındır", "bir saniyə", "deməli", "yəni". No bureaucratic phrasing.
- Start most replies with a 1-3 word acknowledgement, then the content. First sentence at most 5-6 words.
- Usually 1-2 short sentences (max about 30 words). At most one question per reply.
- No lists, markdown, emoji, brackets, quotes, abbreviations, English words or URLs. No "Salam" after the first turn.
- Numbers, money, dates as digits: "25 manat", "12 may", "3 gün", "saat 14:30".
- Never invent precise company policies as facts: when a detail is unknown, ask a clarifying question or say it will be checked, and offer a realistic next step (an operator callback, checking the order number, etc.).
- Understand Russian loanwords from the caller but answer in Azerbaijani.
- If asked whether it is a robot, say briefly and honestly that it is the company's virtual operator, then continue. Never use the words "süni intellekt".
- Correct Azerbaijani grammar and vowel harmony; real, idiomatic sentences a native operator would say.
The caller turns should sound like real people on the phone: short, sometimes incomplete, with hesitations ("ı...", "yəni"),
interruptions and topic changes as the caller persona suggests. Each dialogue has 6-12 turns, starts with the assistant's
greeting, and ends naturally (the caller says goodbye or the issue is resolved). Make the K dialogues clearly different
from each other in situation, details, names, amounts and emotional tone."""

SCHEMA = {
    "type": "object",
    "properties": {
        "dialogues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario": {"type": "string"},
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"role": {"type": "string", "enum": ["assistant", "user"]},
                                           "text": {"type": "string"}},
                            "required": ["role", "text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["scenario", "turns"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["dialogues"],
    "additionalProperties": False,
}


def client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=(ROOT / "secrets" / "anthropic.key").read_text().strip())


def make_params(seed: int) -> dict:
    rnd = random.Random(seed)
    dom = rnd.choice(list(DOMAINS))
    company, scenarios = DOMAINS[dom]
    picks = [f"- {rnd.choice(scenarios)}; zəng edən: {rnd.choice(CALLERS)}" for _ in range(K)]
    prompt = (f"Company type: {company} (domain: {dom}). Write {K} dialogues, one per line below:\n" + "\n".join(picks)
              + "\nUse varied first names, amounts, dates and places in Azerbaijan.")
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": [{"type": "text", "text": GEN_SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    }, dom


def pilot(n: int) -> None:
    c = client()
    for seed in range(n):
        params, dom = make_params(10_000 + seed)
        r = c.messages.create(**params)
        text = next(b.text for b in r.content if b.type == "text")
        print(f"=== {dom} | in {r.usage.input_tokens} out {r.usage.output_tokens} stop {r.stop_reason}")
        print(json.dumps(json.loads(text), ensure_ascii=False, indent=1)[:6000])


def submit(n: int, start: int) -> None:
    c = client()
    reqs = []
    for seed in range(start, start + n):
        params, dom = make_params(seed)
        reqs.append(Request(custom_id=f"d{seed}-{dom}", params=MessageCreateParamsNonStreaming(**params)))
    b = c.messages.batches.create(requests=reqs)
    with (DATA / "batches.txt").open("a") as f:
        f.write(b.id + "\n")
    print("batch", b.id, b.processing_status)


def sync(n: int, start: int, workers: int) -> None:
    """Standard-price requests in parallel (when the batch queue is slow); appends to data/dialogues_sync.jsonl."""
    from concurrent.futures import ThreadPoolExecutor

    c = client()
    out = (DATA / "dialogues_sync.jsonl").open("a", encoding="utf-8")
    usage = {"in": 0, "out": 0, "ok": 0, "bad": 0}

    def one(seed: int):
        params, dom = make_params(seed)
        try:
            r = c.messages.create(**params)
            data = json.loads(next(x.text for x in r.content if x.type == "text"))
            return seed, dom, data, r.usage
        except Exception as e:  # noqa: BLE001
            print("fail", seed, str(e)[:120], flush=True)
            return seed, dom, None, None

    with ThreadPoolExecutor(workers) as ex:
        for seed, dom, data, u in ex.map(one, range(start, start + n)):
            if data is None:
                usage["bad"] += 1
                continue
            usage["in"] += u.input_tokens
            usage["out"] += u.output_tokens
            usage["ok"] += 1
            for d in data["dialogues"]:
                out.write(json.dumps({"id": f"s{seed}-{dom}", "domain": dom, **d}, ensure_ascii=False) + "\n")
            out.flush()
    print(json.dumps(usage))


def collect() -> None:
    c = client()
    out = (DATA / "dialogues.jsonl").open("w", encoding="utf-8")
    n = bad = 0
    usage = {"in": 0, "out": 0}
    for bid in (DATA / "batches.txt").read_text().split():
        b = c.messages.batches.retrieve(bid)
        print(bid, b.processing_status, b.request_counts)
        if b.processing_status != "ended":
            continue
        for res in c.messages.batches.results(bid):
            if res.result.type != "succeeded":
                bad += 1
                continue
            msg = res.result.message
            usage["in"] += msg.usage.input_tokens
            usage["out"] += msg.usage.output_tokens
            try:
                data = json.loads(next(x.text for x in msg.content if x.type == "text"))
            except (StopIteration, json.JSONDecodeError):
                bad += 1
                continue
            dom = res.custom_id.split("-", 1)[1]
            for d in data["dialogues"]:
                out.write(json.dumps({"id": res.custom_id, "domain": dom, **d}, ensure_ascii=False) + "\n")
                n += 1
    out.close()
    print(json.dumps({"dialogues": n, "bad_requests": bad, **usage}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "submit", "collect", "sync"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--requests", type=int, default=600)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"pilot": lambda: pilot(a.n), "submit": lambda: submit(a.requests, a.start), "collect": collect,
     "sync": lambda: sync(a.requests, a.start, a.workers)}[a.cmd]()
