"""Question-intonation eval of T3 checkpoints on the held-out authored question set (question_eval_v1.jsonl).

Per checkpoint: synthesize N Q_YN + N DECL texts (product params, seed 0), STT read-back WER, and the final F0 movement
(median F0 of the last voiced 250 ms minus the median of the preceding 600 ms voiced frames, in semitones).
A natural yes/no question rises at the end, a statement falls; the headline number is rise(Q_YN) - rise(DECL).
Usage: python eval_q.py <name>=<ckpt dir> ... [--n 20]
"""
import json
import os
import sys
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf

ROOT = Path(os.environ.get("AVAZ_ROOT", r"C:\Users\user\Desktop\Projects\Avaz"))
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
from az_tts_text import normalize  # noqa: E402
from cb_models import load_engine, tokenizer_json  # noqa: E402
from rerank import synthesize, words  # noqa: E402
from prosody_stats import stats as prosody  # noqa: E402

N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 20
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
specs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
BASE = ROOT / "models/base-model"
REF = str(ROOT / "models/refs/arif.wav")
rows = [json.loads(line) for line in (ROOT / "train/AzCallLocal/question-lab/question-sft-owner-v3/bundle/question_eval_v1.jsonl")
        .read_text(encoding="utf-8").splitlines()]
pick = [r for r in rows if r["question_type"] == "Q_YN"][:N] + [r for r in rows if r["question_type"] == "DECL"][:N]
stt = None  # created after the first synthesis: ctranslate2 must not load its cuDNN before torch does


def final_rise(path):
    y, sr = librosa.load(path, sr=16000, mono=True)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=160)
    t = np.arange(len(f0)) * 160 / sr
    ok = voiced & np.isfinite(f0)
    if ok.sum() < 20:
        return None
    t_end = t[ok][-1]
    last = ok & (t > t_end - 0.25)
    prev = ok & (t > t_end - 0.85) & (t <= t_end - 0.25)
    if last.sum() < 4 or prev.sum() < 6:
        return None
    return float(12 * np.log2(np.median(f0[last]) / np.median(f0[prev])))


tok = tokenizer_json(BASE, "az", ROOT / "eval/tokenizer")
results = {}
for name, ck in specs:
    out = ROOT / "eval" / f"q_{name}_s{SEED}"
    out.mkdir(parents=True, exist_ok=True)
    engine = load_engine(BASE, "cuda", Path(ck), tok, "az")
    engine.prepare_conditionals(REF, exaggeration=0.5)
    gen = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}
    per = {"Q_YN": [], "DECL": []}
    wers = []
    pros = []
    t0 = time.time()
    for i, r in enumerate(pick):
        text = normalize(r["text"])
        wav, info = synthesize(engine, text, language_id="az", best_of=1, retries=3, seed=SEED, scorer=None, gen_kwargs=gen,
                               keep_wavs=False, early_accept=None, log=lambda m: None)
        if stt is None:
            from faster_whisper import WhisperModel  # noqa: PLC0415  (after torch's cuDNN is loaded)
            stt = WhisperModel(str(ROOT / "models/stt-azcall-soup-v1v2"), device="cpu", compute_type="int8", cpu_threads=8)
        p = out / f"{i:02d}_{r['question_type']}.wav"
        sf.write(p, wav, engine.sr)
        hyp = " ".join(s.text for s in stt.transcribe(str(p), language="az", beam_size=5)[0])
        wers.append(jiwer.wer(words(text), words(hyp)))
        ps = prosody(str(p), text)
        if ps:
            pros.append(ps)
        fr = final_rise(str(p))
        if fr is not None:
            per[r["question_type"]].append(fr)
    q, d = np.mean(per["Q_YN"]), np.mean(per["DECL"])
    results[name] = {"wer": round(float(np.mean(wers)), 3), "rise_Q_YN_st": round(float(q), 2), "rise_DECL_st": round(float(d), 2),
                     "q_minus_decl_st": round(float(q - d), 2), "n_q": len(per["Q_YN"]), "n_d": len(per["DECL"]),
                     "sec": round(time.time() - t0),
                     # roadmap guards: pace 7.0-7.9 syl/s, pause ratio 0.17-0.24, F0 range >= 90 % of control
                     **{k: round(float(np.median([x[k] for x in pros if k in x])), 3)
                        for k in ("syl_per_s", "pause_ratio", "f0_range_st") if pros}}
    print(name, results[name], flush=True)
    del engine
    import torch  # noqa: E402
    torch.cuda.empty_cache()
(ROOT / "eval" / ("q_results_" + "_".join(n for n, _ in specs) + f"_s{SEED}.json")).write_text(json.dumps(results, indent=1), encoding="utf-8")



