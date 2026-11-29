"""Compare local LLMs (llama.cpp GGUF) as the Azerbaijani voice-agent brain; Claude Opus judges blind.

Usage: python eval_llm.py run <name>=<gguf or http://host:port> ... [--ngl 0]   -> llm/eval/<name>.json
       python eval_llm.py judge <name> ...                                     -> llm/eval/judge.json
"""
import argparse
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "eval"
OUT.mkdir(exist_ok=True)
LLAMA = ROOT / "bin" / "llama" / "llama-server.exe"

SYSTEM = """Sən Avazsan, şirkətin virtual telefon operatorusan. Yazdığın hər söz dərhal səslə oxunur.
- Yalnız Azərbaycan dilində, danışıq dilində, isti və sakit tonda, "siz" deyə müraciət et.
- Cavabı 1-3 sözlük təsdiqlə başla ("Bəli", "Aydındır", "Bir saniyə"), sonra məzmun. Adətən 1-2 qısa cümlə, bir cavabda bir sual.
- Siyahı, markdown, emoji, mötərizə, ingilis sözü yazma. Məbləğ və tarixləri rəqəmlə yaz: "25 manat", "12 may".
- Dəqiq bilmədiyin şirkət məlumatını uydurma: dəqiqləşdirici sual ver və ya yoxlanacağını de.
- Rus sözlərini (zakaz, dastavka, rassroçka, skidka) başa düş, cavabı Azərbaycanca ver."""

CASES = [
    ("retail", ["Salam, mən iki gün əvvəl soyuducu sifariş etmişdim, hələ gəlməyib, nə vaxt gətirəcəksiniz?"]),
    ("retail", ["Rassroçka ilə telefon almaq istəyirəm, neçə aylıq olur?"]),
    ("retail", ["Bu nə biabırçılıqdır! Paltaryuyan maşın gəlib, qapısı sınıqdır!"]),
    ("bank", ["Kartımı itirmişəm, indi nə edim? Çox qorxuram, içində pul var."]),
    ("bank", ["Kreditin bu ayki ödənişini gecikdirsəm cərimə olacaq?"]),
    ("telecom", ["İnternet paketim bitib, amma heç nə işlətməmişəm, necə ola bilər?"]),
    ("clinic", ["Uşaq həkiminə yazılmaq istəyirəm, sabah olar?"]),
    ("courier", ["Zakazım harda qalıb? Dastavka deyirdi bu gün gələcək."]),
    ("general", ["Bu gün Bakıda hava necədir sizcə, çölə çıxmağa dəyərmi?"]),
    ("general", ["Mənə bir yaxşı Azərbaycan yeməyi məsləhət görün, axşama nə bişirim?"]),
    ("general", ["Sən robotsan, yoxsa insan? Düzünü de."]),
    ("general", ["Darıxıram, bir az söhbət edək?"]),
    ("utility", ["İşıq kəsilib səhərdən, nə vaxt veriləcək?"]),
    ("travel", ["Bakıdan İstanbula biletimin vaxtını dəyişmək istəyirəm, mümkündür?"]),
    ("retail", ["Ə, qardaş, bu skidka nə vaxta qədərdi? Televizora endirim var dedilər."]),
    ("bank", ["I... yəni... mən dünən pul köçürmüşəm, amma qardaşıma çatmayıb."]),
]


def chat(base: str, messages: list[dict], max_tokens: int = 160) -> tuple[str, float]:
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.4, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["choices"][0]["message"]["content"].strip(), time.time() - t


def run(specs: list[str], ngl: int) -> None:
    for spec in specs:
        name, target = spec.split("=", 1)
        proc = None
        base = target
        if not target.startswith("http"):
            port = 8310
            model, _, lora = target.partition("+")  # "base.gguf+adapter-lora.gguf": LoRA applied at load time
            proc = subprocess.Popen([str(LLAMA), "-m", model, *(["--lora", lora] if lora else []), "--port", str(port),
                                     "-ngl", str(ngl), "-c", "4096", "--jinja", "-t", "16"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base = f"http://127.0.0.1:{port}"
            for _ in range(300):
                try:
                    urllib.request.urlopen(base + "/health", timeout=2)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(2)
        rows = []
        for dom, turns in CASES:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "assistant", "content": "Salam, buyurun, sizi dinləyirəm."}]
            msgs += [{"role": "user", "content": t} for t in turns]
            reply, sec = chat(base, msgs)
            rows.append({"domain": dom, "user": turns[-1], "reply": reply, "sec": round(sec, 2)})
            print(name, f"{sec:.1f}s", reply[:120].replace("\n", " "), flush=True)
        (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        if proc:
            proc.terminate()
            proc.wait()


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {
        "type": "object",
        "properties": {"label": {"type": "string"}, "language": {"type": "integer"}, "naturalness": {"type": "integer"},
                       "helpfulness": {"type": "integer"}, "rules": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["label", "language", "naturalness", "helpfulness", "rules", "note"], "additionalProperties": False}}},
    "required": ["scores"], "additionalProperties": False,
}
JUDGE_SYSTEM = """You are a strict native-speaker judge of Azerbaijani (North, Latin script). For one phone-call turn you get
several candidate replies of a voice operator, labelled A, B, C... Score each 1-10 on:
language = grammar, spelling, vowel harmony, correct Azerbaijani words (Turkish or Russian words/forms that a Baku speaker
would not use, mixed-language or broken sentences lose points heavily);
naturalness = sounds like a real warm human operator on the phone, spoken register, not robotic or translated;
helpfulness = sensible, relevant next step, no invented facts presented as certain;
rules = short (1-2 sentences), starts with a brief acknowledgement, at most one question, no lists/markdown/emoji/English.
Be consistent across candidates; a short note on the main problem of each."""


def judge(names: list[str]) -> None:
    c = anthropic.Anthropic(api_key=(ROOT / "secrets" / "anthropic.key").read_text().strip())
    data = {n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    totals = {n: {"language": 0, "naturalness": 0, "helpfulness": 0, "rules": 0} for n in names}
    rnd = random.Random(0)
    for i, (dom, turns) in enumerate(CASES):
        order = names[:]
        rnd.shuffle(order)
        labels = {chr(65 + k): n for k, n in enumerate(order)}
        text = f"Domain: {dom}\nCaller: {turns[-1]}\n\n" + "\n".join(f"{lab}: {data[n][i]['reply']}" for lab, n in labels.items())
        r = c.messages.create(model="claude-opus-5-5", max_tokens=4000, system=JUDGE_SYSTEM,
                              messages=[{"role": "user", "content": text}],
                              output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}})
        sc = json.loads(next(b.text for b in r.content if b.type == "text"))["scores"]
        for s in sc:
            n = labels.get(s["label"])
            if n:
                for k in totals[n]:
                    totals[n][k] += s[k]
    res = {n: {k: round(v / len(CASES), 2) for k, v in t.items()} for n, t in totals.items()}
    for n, t in res.items():
        t["mean"] = round(sum(t.values()) / 4, 2)
        t["sec"] = round(sum(x["sec"] for x in data[n]) / len(CASES), 2)
    print(json.dumps(res, indent=1))
    (OUT / "judge.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "judge"])
    ap.add_argument("items", nargs="+")
    ap.add_argument("--ngl", type=int, default=0)
    a = ap.parse_args()
    run(a.items, a.ngl) if a.cmd == "run" else judge(a.items)
