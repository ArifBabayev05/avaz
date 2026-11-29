"""Stock vs fast T3 decoding on the product model: logit agreement, speed per stage, STT read-back.
WSL: ~/azcall/venv/bin/python bench_fast_t3.py [--ckpt ~/azcall/models/avaz-5-s1250] [--seeds 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "azcall/repo/training/tts/chatterbox"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SENTENCES = [
    "Aydındır, narahat olmayın, indi yoxlayıram.",
    "Hissəli ödəniş üç, altı, on iki və on səkkiz aya mümkündür.",
    "Sifarişiniz artıq yoldadır, təxminən yarım saata çatacaq.",
    "Bəli, olar.",
    "Zəmanət adətən zavod qüsurlarını əhatə edir, düşmə nəticəsində sınan ekranı isə əhatə etmir.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HOME / "azcall/models/avaz-5-s1250"))
    ap.add_argument("--ref", default=str(HOME / "azcall/repo/work/tts-data/chatterbox-v1/refs/arif.wav"))
    ap.add_argument("--base", default=str(next((HOME / "azcall/hf/hub/models--ResembleAI--chatterbox/snapshots").iterdir())))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--stt", default=str(HOME / "azcall/models/asr-soup-v124-ct2"))
    args = ap.parse_args()

    import numpy as np
    import torch
    from cb_models import TOKENIZER_FILE, load_engine, set_repetition_guard

    import fast_t3

    set_repetition_guard("relaxed")
    ckpt = Path(args.ckpt)
    engine = load_engine(Path(args.base), "cuda", ckpt, ckpt / TOKENIZER_FILE, "az")
    engine.prepare_conditionals(args.ref, exaggeration=0.5)
    print("dtype", next(engine.t3.parameters()).dtype, flush=True)

    # stage timing: wrap t3.inference and s3gen.inference
    times = {}

    def timed(name, fn):
        def wrap(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            times[name] = times.get(name, 0) + time.perf_counter() - t0
            if name == "t3":
                times["tokens"] = times.get("tokens", 0) + int(out.shape[-1])
            return out
        return wrap

    s3 = engine.s3gen.inference
    engine.s3gen.inference = timed("s3gen", s3)

    from faster_whisper import WhisperModel
    stt = WhisperModel(args.stt, device="cuda", compute_type="float16")

    def wer(ref, hyp):
        import re
        norm = lambda s: re.sub(r"[^\w\s]", " ", s.lower()).split()
        r, h = norm(ref), norm(hyp)
        d = np.arange(len(h) + 1)
        for i, rw in enumerate(r, 1):
            prev, d[0] = d[0], i
            for j, hw in enumerate(h, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
        return d[len(h)] / max(1, len(r))

    def run(tag):
        times.clear()
        audio_s, errs, wall = 0.0, [], 0.0
        for seed in range(args.seeds):
            for s in SENTENCES:
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                wav = engine.generate(s, language_id="az", exaggeration=0.5, cfg_weight=0.5, temperature=0.8,
                                      repetition_penalty=1.2)
                wall += time.perf_counter() - t0
                y = wav.squeeze().numpy()
                audio_s += len(y) / engine.sr
                import librosa
                y16 = librosa.resample(y, orig_sr=engine.sr, target_sr=16000)
                segs, _ = stt.transcribe(y16, language="az", beam_size=1)
                errs.append(wer(s, " ".join(x.text for x in segs)))
        n = args.seeds * len(SENTENCES)
        res = {"tag": tag, "rtf": round(wall / audio_s, 3), "wall_per_utt": round(wall / n, 3),
               "t3_ms_per_token": round(1000 * times.get("t3", 0) / max(1, times.get("tokens", 1)), 2),
               "t3_s": round(times.get("t3", 0), 2), "s3gen_s": round(times.get("s3gen", 0), 2), "wall_s": round(wall, 2),
               "audio_s": round(audio_s, 1), "wer": round(float(np.mean(errs)), 3), "bad": int(sum(e > 0.15 for e in errs))}
        print(json.dumps(res), flush=True)
        return res

    t3 = engine.t3
    orig = t3.inference
    t3.inference = timed("t3", orig)
    slow = run("stock")
    # the fast loop under the same timer
    fast = fast_t3.FastT3(t3)
    t3._slow_inference = orig
    t3._fast = fast
    with torch.inference_mode():
        text = SENTENCES[2]
        toks = engine.tokenizer.text_to_tokens(text, language_id="az").to("cuda")
        toks = torch.cat([toks, toks])
        toks = torch.nn.functional.pad(toks, (1, 0), value=t3.hp.start_text_token)
        toks = torch.nn.functional.pad(toks, (0, 1), value=t3.hp.stop_text_token)
        print("verify", json.dumps(fast_t3.verify(t3, engine.conds.t3, toks)), flush=True)
    t3.inference = timed("t3", fast.inference)
    quick = run("fast")
    print("SPEEDUP t3 x%.2f, total x%.2f" % (slow["t3_s"] / max(1e-6, quick["t3_s"]), slow["wall_s"] / quick["wall_s"]))

    # where a step's time goes: graph replay alone vs the whole sampling step
    with torch.inference_mode():
        e = torch.zeros(2, 1, fast.C, device="cuda", dtype=fast.dtype)
        for _ in range(5):
            fast.step(e, 300)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(200):
            fast.step(e, 300)
        torch.cuda.synchronize()
        print("replay_ms", round((time.perf_counter() - t0) / 200 * 1000, 2), flush=True)

    # bf16 copy of the same T3 (weights + cache): half the memory traffic per step
    import copy
    stash = {k: t3.__dict__.pop(k) for k in ("inference", "_slow_inference", "_fast") if k in t3.__dict__}
    t3b = copy.deepcopy(t3).to(torch.bfloat16)
    t3.__dict__.update(stash)
    fast_b = fast_t3.FastT3(t3b)
    t3b._slow_inference = t3b.inference
    def bf16_inference(**kw):
        kw["t3_cond"] = kw["t3_cond"].to(device="cuda", dtype=torch.bfloat16) if hasattr(kw["t3_cond"], "to") else kw["t3_cond"]
        out = fast_b.inference(**kw)
        return out
    engine.t3 = t3b
    t3b.inference = timed("t3", bf16_inference)
    with torch.inference_mode():
        e = torch.zeros(2, 1, fast_b.C, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):
            fast_b.step(e, 300)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(200):
            fast_b.step(e, 300)
        torch.cuda.synchronize()
        print("replay_ms_bf16", round((time.perf_counter() - t0) / 200 * 1000, 2), flush=True)
    try:
        half = run("fast-bf16")
        print("SPEEDUP bf16 t3 x%.2f, total x%.2f" % (slow["t3_s"] / max(1e-6, half["t3_s"]), slow["wall_s"] / half["wall_s"]))
    except Exception as exc:  # noqa: BLE001
        import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
