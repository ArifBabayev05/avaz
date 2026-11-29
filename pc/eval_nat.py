"""Naturalness eval of T3 checkpoints on everyday operator speech (complements eval_q.py, which only scores questions).

Sentences: 40 operator turns of the Claude-written call dialogues (llm/data, never TTS training data), 5-24 words, fixed
in eval/nat_sentences.json. Per checkpoint and seed, raw model output (best_of=1, product params, owner reference):
  wer       STT read-back word error rate (intelligibility, slips)
  dnsmos    DNSMOS OVRL / SIG (Microsoft's no-reference quality predictor)
  spk_sim   ECAPA cosine to the reference voice (identity)
  f0_range_st, syl_per_s, pause_ratio   prosody (flat F0 = robotic; NATURALNESS_ROADMAP guards)
Wavs stay in eval/nat/<name>/s<seed>/ for the owner's blind A/B page (python eval_nat.py --ab a b).

python eval_nat.py avaz5=models/avaz-5-s1250 avaz6=models/ckpt-avaz6 --seed 0
python eval_nat.py --ab avaz5 avaz6 --seed 0      -> eval/nat_ab_avaz5_avaz6.html
"""
import html
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("AVAZ_ROOT", r"C:\Users\user\Desktop\Projects\Avaz"))
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
SENTS = ROOT / "eval/nat_sentences.json"
REF = ROOT / "models/refs/arif.wav"
GEN_REF = None  # --hybrid sets the clean S3Gen reference
GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}


def sentences() -> list[str]:
    if SENTS.exists():
        return json.loads(SENTS.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (ROOT / "llm/data/dialogues.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rnd = random.Random(11)
    rnd.shuffle(rows)
    out, per_domain = [], {}
    for d in rows:  # one mid-call operator turn per dialogue (greetings are all alike), at most 5 per domain
        turns = [t["text"] for t in d["turns"][2:] if t["role"] == "assistant" and 5 <= len(t["text"].split()) <= 24]
        if turns and per_domain.get(d["domain"], 0) < 5:
            t = rnd.choice(turns)
            if t not in out:
                out.append(t)
                per_domain[d["domain"]] = per_domain.get(d["domain"], 0) + 1
        if len(out) == 40:
            break
    SENTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def robust_f0_range(y: np.ndarray, sr: int = 16000) -> float:
    """5-95 % F0 range in semitones around the clip median, octave jumps and creak (|dev| >= 9 st) dropped.
    prosody_stats' f0_range_st counts those errors: ~17 st on the noisy product reference vs ~5.5 st here."""
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=300, sr=sr, frame_length=1024, hop_length=160)
    f = f0[voiced & ~np.isnan(f0)]
    if len(f) < 20:
        return float("nan")
    st = 12 * np.log2(f / np.median(f))
    st = st[np.abs(st) < 9]
    return float(np.percentile(st, 95) - np.percentile(st, 5))


def run(specs: list[tuple[str, str]], seed: int) -> None:
    import jiwer
    import soundfile as sf
    import torch
    from az_tts_text import normalize
    from cb_models import load_engine, tokenizer_json
    from prosody_stats import stats as prosody
    from rerank import synthesize, words
    from voice_refs import prepare_voice

    texts = sentences()
    tok = tokenizer_json(ROOT / "models/base-model", "az", ROOT / "eval/tokenizer")
    rows = {}
    for name, ck in specs:
        out = ROOT / "eval/nat" / name / f"s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        eng = load_engine(ROOT / "models/base-model", "cuda", Path(ck), tok, "az")
        prepare_voice(eng, REF, GEN_REF)
        if FAST:  # --fast: bf16 T3 with the CUDA-graph decoder (fast_t3.py), the live-latency candidate
            import fast_t3
            eng.t3 = eng.t3.to(torch.bfloat16)
            fast_t3.install(eng.t3)
        t0 = time.time()
        for i, text in enumerate(texts):
            p = out / f"{i:02d}.wav"
            if not p.exists():
                wav, _ = synthesize(eng, normalize(text), language_id="az", best_of=1, retries=3, seed=seed, gen_kwargs=GEN,
                                    log=lambda m: None)
                sf.write(p, wav, eng.sr)
        rows[name] = {"synth_s": round(time.time() - t0)}
        del eng
        torch.cuda.empty_cache()
    # scoring after synthesis: ctranslate2 / speechbrain load their own CUDA/cuDNN only once torch's is in place
    from faster_whisper import WhisperModel
    from speechbrain.inference.speaker import EncoderClassifier
    from speechmos import dnsmos
    import librosa
    stt = WhisperModel(str(ROOT / "models/stt-azcall-soup-v1v2"), device="cpu", compute_type="int8", cpu_threads=8)
    ecapa = EncoderClassifier.from_hparams(source=str(ROOT / "models/ecapa-voxceleb"), savedir=str(ROOT / "models/ecapa-voxceleb"),
                                           run_opts={"device": "cpu"}, overrides={"pretrained_path": (ROOT / "models/ecapa-voxceleb").as_posix()})

    def emb(y):
        return ecapa.encode_batch(torch.tensor(y)[None]).squeeze().numpy()

    ref = emb(librosa.load(str(REF), sr=16000)[0])
    for name, _ in specs:
        out = ROOT / "eval/nat" / name / f"s{seed}"
        wers, mos, sig, sims, pros, f0r = [], [], [], [], [], []
        for i, text in enumerate(texts):
            p = str(out / f"{i:02d}.wav")
            y, _ = librosa.load(p, sr=16000)
            hyp = " ".join(s.text for s in stt.transcribe(p, language="az", beam_size=5)[0])
            wers.append(jiwer.wer(words(normalize(text)), words(hyp)) if words(hyp) else 1.0)
            m = dnsmos.run(np.clip(y, -1.0, 1.0), sr=16000)  # a take can overshoot +-1 (DNSMOS rejects it)
            mos.append(float(m["ovrl_mos"]))
            sig.append(float(m["sig_mos"]))
            e = emb(y)
            sims.append(float(np.dot(e, ref) / (np.linalg.norm(e) * np.linalg.norm(ref) + 1e-9)))
            f0r.append(robust_f0_range(y))
            ps = prosody(p, normalize(text))
            if ps:
                pros.append(ps)
        rows[name].update({"wer": round(float(np.mean(wers)), 3), "wer_bad": sum(w > 0.2 for w in wers),
                           "dnsmos": round(float(np.mean(mos)), 3), "dnsmos_sig": round(float(np.mean(sig)), 3),
                           "spk_sim": round(float(np.mean(sims)), 3),
                           "f0_robust_st": round(float(np.nanmedian(f0r)), 2),
                           **{k: round(float(np.median([x[k] for x in pros if k in x])), 3)
                              for k in ("syl_per_s", "pause_ratio", "f0_range_st") if pros}})
        print(name, rows[name], flush=True)
    path = ROOT / "eval" / ("nat_results_" + "_".join(n for n, _ in specs) + f"_s{seed}.json")
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("JOB-RESULT", json.dumps(rows))


def ab_page(a: str, b: str, seed: int, only: list[int] | None = None) -> None:
    """Blind A/B listening page for the owner: per sentence the two versions in random order; the choice is kept in the
    page (localStorage) and the score / unblinding shows at the end. only = sentence indices to include."""
    texts = sentences()
    rnd = random.Random(f"{a}{b}{seed}")
    items = []
    for i, t in enumerate(texts):
        if only is not None and i not in only:
            continue
        pair = [a, b]
        rnd.shuffle(pair)
        items.append({"text": t, "x": f"nat/{pair[0]}/s{seed}/{i:02d}.wav", "y": f"nat/{pair[1]}/s{seed}/{i:02d}.wav",
                      "xn": pair[0], "yn": pair[1]})
    page = (ROOT / "eval" / f"nat_ab_{a}_{b}.html")
    page.write_text("""<!doctype html><meta charset="utf-8"><title>Avaz kor A/B</title>
<style>body{font:15px system-ui;max-width:780px;margin:30px auto;padding:0 16px;background:#f6f5f0}.r{background:#fff;border:1px solid #ddd;
border-radius:10px;padding:14px;margin:12px 0}.r p{margin:0 0 10px}audio{width:100%;margin:4px 0}button{padding:6px 14px;margin-right:6px}
.on{background:#d8ff35}#s{position:sticky;top:0;background:#111;color:#fff;padding:10px;border-radius:8px}</style>
<p><a href="/secim.html">← Bütün müqayisələr</a></p><div id="s">Hər cümlədə hansı daha təbii, daha canlı səslənir? Seçim: <b id="n">0</b> / """ + str(len(items)) + """ <button onclick="reveal()">Nəticə</button></div>
<div id="list"></div><script>const items=""" + json.dumps(items, ensure_ascii=False) + """;const key='ab-""" + html.escape(f"{a}-{b}-{seed}") + """';
let ch=JSON.parse(localStorage.getItem(key)||'{}');const L=document.getElementById('list');
items.forEach((it,i)=>{const d=document.createElement('div');d.className='r';d.innerHTML=`<p>${i+1}. ${it.text}</p>A <audio controls preload="none" src="${it.x}"></audio>B <audio controls preload="none" src="${it.y}"></audio><button data-v="x">A daha yaxşı</button><button data-v="y">B daha yaxşı</button><button data-v="=">Eynidir</button>`;
d.querySelectorAll('button').forEach(b=>{if(ch[i]===b.dataset.v)b.classList.add('on');b.onclick=()=>{ch[i]=b.dataset.v;localStorage.setItem(key,JSON.stringify(ch));fetch('/vote',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({page:key,choices:ch,pairs:items.map(it=>[it.xn,it.yn])})}).catch(()=>{});d.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));upd()}});L.appendChild(d)});
function upd(){document.getElementById('n').textContent=Object.keys(ch).length}upd();
function reveal(){const s={};items.forEach((it,i)=>{const v=ch[i];if(!v)return;const w=v==='='?'tie':(v==='x'?it.xn:it.yn);s[w]=(s[w]||0)+1});alert(JSON.stringify(s,null,1))}</script>""",
                    encoding="utf-8")
    print(page)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    # --female: the same sentences in another speaker's voice (female2: the Studio female voice, FLEURS read speech; spk273 turned out to be English + two speakers): does the checkpoint clone voices other than the
    # owner's? Names get a "-f" suffix (own wav dirs, result keys and file).
    female = "--female" in sys.argv
    if female:
        REF = ROOT / "models/refs/female/female2.wav"
    # --hybrid: owner T3 conditioning + clean-recording S3Gen prompt (voice_refs.py); names get "-h"
    SFX = ""
    if "--hybrid" in sys.argv and not female:
        from voice_refs import OWNER_GEN
        GEN_REF, SFX = OWNER_GEN, "-h"
    if "--gen-ref" in sys.argv and not female:  # another S3Gen reference, e.g. models/refs/arif-live.wav -> names get "-l"
        GEN_REF = ROOT / sys.argv[sys.argv.index("--gen-ref") + 1]
        SFX = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "-g"
    # --cfg / --exag: sampling parameters other than the product's 0.5 / 0.5; names get "-c<cfg>" / "-e<exag>"
    for flag, key, tag in (("--cfg", "cfg_weight", "-c"), ("--exag", "exaggeration", "-e")):
        if flag in sys.argv:
            GEN[key] = float(sys.argv[sys.argv.index(flag) + 1])
            SFX += tag + str(GEN[key]).replace(".", "")
    # --fast: bf16 T3 + CUDA-graph decoding (fast_t3.py); names get "-fb"
    FAST = "--fast" in sys.argv
    if FAST:
        SFX += "-fb"
    if "--ab" in sys.argv:
        i = sys.argv.index("--ab")
        sfx = "-f" if female else SFX
        ab_page(sys.argv[i + 1] + sfx, sys.argv[i + 2] + sfx, seed)
    else:
        run([(n + ("-f" if female else SFX), ck) for n, ck in (a.split("=", 1) for a in sys.argv[1:] if "=" in a)], seed)
