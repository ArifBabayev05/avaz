"""Landing-page samples with the current best voice.

voices : picks the female reference by STT read-back over test sentences (male = the owner's arif.wav).
samples: re-synthesises every line of landing/public/samples/samples.json (+ curated.json) with best-of-N rerank
         (STT WER + prosody/onset, rerank.py) into public/samples/v2/ and writes samples.v2.json / curated.v2.json;
         the originals stay untouched until the new set is checked and swapped in.
Usage: python gen_landing.py voices --ckpt models/ckpt-az-t3-bos1
       python gen_landing.py samples --ckpt ... --female-ref <wav> --best-of 4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
from az_tts_text import normalize  # noqa: E402
from cb_models import add_lead_in, load_engine, tokenizer_json  # noqa: E402
from rerank import Scorer, synthesize, words  # noqa: E402
from voice_refs import OWNER_GEN, OWNER_T3, prepare_voice  # noqa: E402

BASE = ROOT / "models/base-model"
SAMPLES = ROOT / "project/landing/public/samples"
STT = ROOT / "models/stt-azcall-soup-v1v2"
GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}
TEST = ["Salam, xoş gəlmisiniz, sizə necə kömək edə bilərəm?",
        "Sifarişiniz sabah saat on birdən on dördə qədər çatdırılacaq.",
        "Kartınızı bloklamaq istəyirsiniz, düz başa düşdüm?",
        "Narahat olmayın, bu məsələni indi birlikdə həll edəcəyik.",
        "Qalıq borcunuz qırx beş manat iyirmi beş qəpikdir.",
        "Başqa sualınız varmı? Zəng etdiyiniz üçün təşəkkür edirəm."]


# Same words as a statement and as a question (the BOS-retrained voice separates them), plus emotion and empathy.
INTONATION = [
    ("male", "Sifarişiniz artıq yola çıxıb."), ("male", "Sifarişiniz artıq yola çıxıb?"),
    ("female", "Sabah saat onda gələcəksiniz."), ("female", "Sabah saat onda gələcəksiniz?"),
    ("male", "Vay, nə gözəl xəbərdir! Təbrik edirəm!"),
    ("female", "Çox təəssüf, keçmiş olsun. İndi birlikdə həll edəcəyik."),
]


def engine_for(ckpt: str):
    tok = tokenizer_json(BASE, "az", ROOT / "eval/tokenizer")
    return load_engine(BASE, "cuda", Path(ckpt), tok, "az")


def voices(ckpt: str, refs: list[str]) -> None:
    import jiwer
    eng = engine_for(ckpt)
    sc = Scorer(STT, compute_type="int8", cpu_threads=8)
    out = ROOT / "eval/landing_voices"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for ref in refs:
        eng.prepare_conditionals(ref, exaggeration=0.5)
        wers = []
        for i, t in enumerate(TEST):
            wav, _ = synthesize(eng, normalize(t), language_id="az", best_of=1, retries=3, seed=0, gen_kwargs=GEN)
            sf.write(out / f"{Path(ref).stem}_{i}.wav", wav, eng.sr)
            hyp, _ = sc.transcribe(wav, eng.sr)
            wers.append(jiwer.wer(words(normalize(t)), words(hyp)))
        res[ref] = round(float(np.mean(wers)), 3)
        print(Path(ref).stem, res[ref], flush=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("JOB-RESULT", json.dumps(res))


def samples(ckpt: str, female_ref: str, best_of: int, only_voice: str | None = None, hybrid: bool = True) -> None:
    eng = engine_for(ckpt)
    sc = Scorer(STT, compute_type="int8", cpu_threads=8)
    refs = {"male": str(ROOT / "models/refs/arif.wav"), "female": female_ref}
    out = SAMPLES / "v2"
    out.mkdir(exist_ok=True)
    for name in ("samples", "curated"):
        v2 = SAMPLES / f"{name}.v2.json"
        # --only-voice: redo just that voice's lines on top of an existing v2 set (e.g. a better female reference)
        src = v2 if only_voice and v2.exists() else SAMPLES / f"{name}.json"
        data = json.loads(src.read_text(encoding="utf-8"))
        if name == "samples" and not any(s.get("id") == "intonation" for s in data.get("scenarios", [])):
            data["scenarios"].insert(0, {"id": "intonation", "title": "İntonasiya", "lines": [
                {"voice": v, "text": t} for v, t in INTONATION]})
        lines = [ln for sc_ in data.get("scenarios", []) for ln in sc_.get("lines", [])]
        cur = None
        for k, ln in enumerate(lines):
            voice = ln.get("voice", "male")
            if only_voice and voice != only_voice:
                continue
            if voice != cur:
                if voice == "male" and hybrid:  # owner's T3 conditioning, clean-recording S3Gen prompt (DNSMOS 2.6 -> 3.4)
                    prepare_voice(eng, OWNER_T3, OWNER_GEN)
                else:
                    eng.prepare_conditionals(refs.get(voice, refs["male"]), exaggeration=0.5)
                cur = voice
            wav, info = synthesize(eng, normalize(ln["text"]), language_id="az", best_of=best_of, retries=3, seed=0,
                                   scorer=sc, gen_kwargs=GEN)
            wav = add_lead_in(wav, eng.sr, 150, 15)
            fn = f"{name}-{k:02d}-{voice}.wav"
            sf.write(out / fn, wav, eng.sr)
            ln["src"] = f"/samples/v2/{fn}"
            ln["duration"] = round(len(wav) / eng.sr, 2)
            ln.pop("label", None)
            ch = info["candidates"][info["chosen"]]
            print(fn, ch.get("wer"), round(ln["duration"], 2), flush=True)
        (SAMPLES / f"{name}.v2.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("JOB-DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["voices", "samples"])
    ap.add_argument("--ckpt", default=str(ROOT / "models/ckpt-az-t3-bos1"))
    ap.add_argument("--refs", nargs="*", default=[])
    ap.add_argument("--female-ref")
    ap.add_argument("--best-of", type=int, default=4)
    ap.add_argument("--only-voice", choices=["male", "female"])
    ap.add_argument("--plain-male", action="store_true", help="male voice from arif.wav only (no clean S3Gen prompt)")
    a = ap.parse_args()
    voices(a.ckpt, a.refs) if a.cmd == "voices" else samples(a.ckpt, a.female_ref, a.best_of, a.only_voice, not a.plain_male)
