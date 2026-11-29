"""Landing "live call" showcase: whole customer <-> Avaz phone conversations voiced by the model, both roles.

Avaz = the product voice (arif.wav), customer = the female landing reference. Every turn is best-of-N reranked (STT WER +
prosody/onset), loudness-matched, and joined with short natural gaps. Output (wideband, 24 kHz):
project/landing/public/samples/showcase/<id>.wav + showcase.json {calls: [{id, title, src, duration, turns: [{role,
start, end, text}]}]} for the landing player (live transcript with roles).

python gen_showcase.py --ckpt models/avaz-5-s1250 --customer-ref models/refs/female/female2.wav --best-of 6
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
from az_tts_text import normalize  # noqa: E402
from cb_models import load_engine, tokenizer_json  # noqa: E402
from rerank import Scorer, synthesize  # noqa: E402
from voice_refs import OWNER_GEN, OWNER_T3, prepare_voice  # noqa: E402

OUT = ROOT / "project/landing/public/samples/showcase"
GEN = {"cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}
# (role, text): "a" = Avaz (operator), "c" = customer. Fictional companies and people; numbers as words.
CALLS = [
    ("bank", "Bank · itmiş kart", [
        ("a", "Salam, dəstək xəttinə xoş gəlmisiniz. Mənim adım Avazdır, sizə necə kömək edə bilərəm?"),
        ("c", "Salam. Deyəsən kartımı itirmişəm, səhərdən tapa bilmirəm. Çox narahatam."),
        ("a", "Narahat olmayın, indi birlikdə həll edəcəyik. Kartınızın son dörd rəqəmini deyə bilərsiniz?"),
        ("c", "Hə, dörd, yeddi, iki, bir."),
        ("a", "Təşəkkür edirəm. Kartınız artıq bloklanıb, heç kim ondan istifadə edə bilməz."),
        ("c", "Sağ olun, ürəyim yerinə gəldi. Bəs pulum yerindədir?"),
        ("a", "Bəli, bütün vəsait hesabınızda qalır. Son ödəniş dünən axşam marketdə olub, on iki manat. Bunu siz etmisiniz?"),
        ("c", "Hə, o mənəm, çörək almışdım."),
        ("a", "Çox gözəl. Yeni kartı ünvanınıza göndərək, yoxsa filialdan götürəcəksiniz?"),
        ("c", "Filialdan götürərəm, Nərimanovdakından."),
        ("a", "Oldu. Yeni kartınız üç iş günü ərzində Nərimanov filialında hazır olacaq, hazır olanda sizə mesaj gələcək."),
        ("c", "Çox sağ olun, çox kömək etdiniz."),
        ("a", "Dəyməz. Xoş gün arzulayıram!"),
    ]),
    ("delivery", "Çatdırılma · gecikən sifariş", [
        ("a", "Salam, çatdırılma xidmətidir, sizi eşidirəm."),
        ("c", "Salam. Dünən sifariş vermişdim, bu gün gəlməli idi, hələ yoxdur."),
        ("a", "Başa düşürəm, gözləmək xoş deyil. Sifariş nömrənizi deyə bilərsiniz?"),
        ("c", "Bir saniyə... Hə, səkkiz yüz qırx beş."),
        ("a", "Tapdım. Kuryerimiz artıq yoldadır, təxminən iyirmi dəqiqəyə ünvanınızda olacaq."),
        ("c", "İyirmi dəqiqə? Mən on beş dəqiqəyə evdən çıxmalıyam axı."),
        ("a", "Elədirsə, sifarişi qonşunuza təhvil verək, yoxsa axşam saat yeddidən sonraya keçirək?"),
        ("c", "Axşama keçirin, yeddidən sonra evdəyəm."),
        ("a", "Oldu, çatdırılmanı bu axşam saat yeddi ilə doqquz arasına keçirdim. Gecikməyə görə üzr istəyirik, növbəti sifarişinizə on faiz endirim də əlavə etdim."),
        ("c", "Ay, nə yaxşı! Təşəkkür edirəm."),
        ("a", "Biz təşəkkür edirik. Xoş axşamlar!"),
    ]),
    ("clinic", "Klinika · həkim qəbulu", [
        ("a", "Salam, klinikanın qeydiyyat xidmətidir. Sizə necə kömək edə bilərəm?"),
        ("c", "Salam, uşaq həkiminə yazılmaq istəyirəm. Qızım iki gündür öskürür."),
        ("a", "Keçmiş olsun. Qızınızın neçə yaşı var?"),
        ("c", "Beş yaşı var."),
        ("a", "Aydındır. Sabah doktor Leyla Məmmədova qəbul edir. Səhər saat onda gəlmək sizə uyğundur, yoxsa günortadan sonra?"),
        ("c", "Səhər olsa, daha yaxşıdır."),
        ("a", "Yaxşı, sizi sabah saat ona yazdım. Qızınızın adını deyə bilərsiniz?"),
        ("c", "Aysel. Aysel Həsənova."),
        ("a", "Təşəkkür edirəm. Aysel sabah saat onda, ikinci mərtəbədə, iki yüz on ikinci otaqda gözlənilir. Zəhmət olmasa, on dəqiqə tez gəlin."),
        ("c", "Oldu, mütləq gələcəyik. Sağ olun."),
        ("a", "Sağlam olun, qızınıza da şəfa arzulayıram."),
    ]),
]


def loudness(wav: np.ndarray, sr: int, target: float = -20.0) -> np.ndarray:
    import pyloudnorm as pyln
    lufs = pyln.Meter(sr).integrated_loudness(wav)
    if not np.isfinite(lufs):
        return wav
    out = wav * 10 ** ((target - lufs) / 20)
    return np.clip(out, -0.97, 0.97).astype(np.float32)


def trim(wav: np.ndarray, sr: int, pad_s: float = 0.04, rel_db: float = -40.0) -> np.ndarray:
    """Cut leading/trailing silence so the gaps between turns are ours, not the model's."""
    hop = int(sr * 0.01)
    rms = np.array([np.sqrt(np.mean(wav[i:i + hop] ** 2) + 1e-12) for i in range(0, len(wav) - hop, hop)])
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    on = np.where(db > rel_db)[0]
    if not len(on):
        return wav
    a, b = max(0, on[0] * hop - int(pad_s * sr)), min(len(wav), (on[-1] + 1) * hop + int(pad_s * sr))
    out = wav[a:b].copy()
    fade = min(len(out) // 4, int(0.015 * sr))
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out


def main(ckpt: str, customer_ref: str, best_of: int, only: list[str], customer_ckpt: str | None = None) -> None:
    tok = tokenizer_json(ROOT / "models/base-model", "az", ROOT / "eval/tokenizer")
    eng_a = load_engine(ROOT / "models/base-model", "cuda", Path(ckpt), tok, "az")
    # avaz-5 is tuned so hard on the owner's voice that other references lose words (landing female lines: WER 0.25-0.6
    # where the male line is 0): the customer may come from another checkpoint
    eng_c = eng_a if not customer_ckpt or Path(customer_ckpt) == Path(ckpt) else         load_engine(ROOT / "models/base-model", "cuda", Path(customer_ckpt), tok, "az")
    engines = {"a": eng_a, "c": eng_c}
    sc = Scorer(ROOT / "models/stt-azcall-soup-v1v2", compute_type="int8", cpu_threads=8)
    conds = {}
    # Avaz = hybrid owner voice (T3 from arif.wav, S3Gen from the clean recording), customer = one reference
    conds["a"] = prepare_voice(eng_a, OWNER_T3, OWNER_GEN, exaggeration=0.5)
    conds["c"] = prepare_voice(eng_c, customer_ref, exaggeration=0.6)
    # second opinion for weak customer turns: the operator's checkpoint with the customer's voice (a take that stopped
    # after 0.75 s of a 4 s line came out of bos1 once)
    alt = None
    if eng_c is not eng_a:
        eng_a.prepare_conditionals(str(customer_ref), exaggeration=0.6)
        alt = (eng_a, eng_a.conds)
    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / "showcase.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {"calls": []}
    for cid, title, turns in CALLS:
        if only and cid not in only:
            continue
        rnd = random.Random(cid)
        sr = eng_a.sr
        parts, meta, t, prev = [np.zeros(int(0.35 * sr), np.float32)], [], 0.35, None
        for k, (role, text) in enumerate(turns):
            eng = engines[role]
            eng.conds = conds[role]
            wav, info = synthesize(eng, normalize(text), language_id="az", best_of=best_of, retries=3, seed=k,
                                   scorer=sc, gen_kwargs={**GEN, "exaggeration": 0.6 if role == "c" else 0.5})
            wer = info["candidates"][info["chosen"]].get("wer")
            if role == "c" and alt and (wer is None or wer > 0.15):
                alt[0].conds = alt[1]
                wav2, info2 = synthesize(alt[0], normalize(text), language_id="az", best_of=best_of, retries=3, seed=k + 100,
                                         scorer=sc, gen_kwargs={**GEN, "exaggeration": 0.6})
                wer2 = info2["candidates"][info2["chosen"]].get("wer")
                print(cid, k, "fallback ckpt wer", wer2, "vs", wer, flush=True)
                if wer2 is not None and (wer is None or wer2 < wer):
                    wav, info = wav2, info2
            wav = loudness(trim(np.asarray(wav, np.float32), sr), sr, -20.0 if role == "a" else -21.0)
            if prev is not None:
                # a reply comes faster after a question or a short answer, slower after a long explanation
                gap = rnd.uniform(0.22, 0.38) if prev.rstrip().endswith("?") or len(prev.split()) < 6 else rnd.uniform(0.35, 0.6)
                parts.append(np.zeros(int(gap * sr), np.float32))
                t += gap
            parts.append(wav)
            meta.append({"role": "operator" if role == "a" else "customer", "start": round(t, 2),
                         "end": round(t + len(wav) / sr, 2), "text": text})
            t += len(wav) / sr
            prev = text
            ch = info["candidates"][info["chosen"]]
            print(cid, k, role, "wer", ch.get("wer"), "s", round(len(wav) / sr, 2), flush=True)
        parts.append(np.zeros(int(0.5 * sr), np.float32))
        y = np.concatenate(parts)
        sf.write(OUT / f"{cid}.wav", y, sr)
        index["calls"] = [c for c in index["calls"] if c["id"] != cid] + [
            {"id": cid, "title": title, "src": f"/samples/showcase/{cid}.wav", "duration": round(len(y) / sr, 2),
             "turns": meta}]
        order = [c[0] for c in CALLS]
        index["calls"].sort(key=lambda c: order.index(c["id"]) if c["id"] in order else 99)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        print("call", cid, round(len(y) / sr, 1), "s", flush=True)
    print("JOB-DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models/avaz-5-s1250"))
    ap.add_argument("--customer-ref", default=str(ROOT / "models/refs/female/female2.wav"))
    ap.add_argument("--best-of", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--customer-ckpt", help="checkpoint for the customer turns (default: --ckpt)")
    a = ap.parse_args()
    main(a.ckpt, a.customer_ref, a.best_of, a.only, a.customer_ckpt)
