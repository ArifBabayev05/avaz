"""Owner A/B of the reranker scoring: the same best-of-4 candidates (product voice avaz-5 as the Studio's arif-hybrid),
picked once with rerank v1 (pause target 0.20 both ways, prosody_stats F0 range >= 12 st) and once with v2
(octave-filtered F0, only rushed takes lose, prosody weighs twice). Writes eval/nat/avaz5-r1|r2/s0/NN.wav and a blind
A/B page with only the sentences where the two picks differ: eval/nat_ab_avaz5-r1_avaz5-r2.html.

python ab_rerank.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
import rerank  # noqa: E402
from az_tts_text import normalize  # noqa: E402
from cb_models import load_engine, tokenizer_json  # noqa: E402
from voice_refs import OWNER_GEN, OWNER_T3, prepare_voice  # noqa: E402

GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}


def main() -> None:
    texts = json.loads((ROOT / "eval/nat_sentences.json").read_text(encoding="utf-8"))
    tok = tokenizer_json(ROOT / "models/base-model", "az", ROOT / "eval/tokenizer")
    eng = load_engine(ROOT / "models/base-model", "cuda", ROOT / "models/avaz-5-s1250", tok, "az")
    prepare_voice(eng, OWNER_T3, OWNER_GEN)
    sc = rerank.Scorer(ROOT / "models/stt-azcall-soup-v1v2", compute_type="int8", cpu_threads=8)
    out1, out2 = (ROOT / "eval/nat/avaz5-r1/s0"), (ROOT / "eval/nat/avaz5-r2/s0")
    out1.mkdir(parents=True, exist_ok=True)
    out2.mkdir(parents=True, exist_ok=True)
    differ, log = [], []
    for i, text in enumerate(texts):
        t = normalize(text)
        _, info = rerank.synthesize(eng, t, language_id="az", best_of=4, retries=3, seed=0, scorer=sc, gen_kwargs=GEN,
                                    keep_wavs=True)
        cands = [c for c in info["candidates"] if c.get("wav") is not None]
        v1 = min(range(len(cands)), key=lambda k: cands[k].get("score", 9))
        scores2 = []
        for c in cands:
            row = dict(c)
            if not row.get("early_stop") and row["audio_s"] >= 0.5:
                row["f0_robust_st"] = rerank.robust_f0_range(np.asarray(c["wav"], np.float32), eng.sr)
            row["prosody_penalty"] = rerank.prosody_penalty(row, "v2")
            scores2.append(rerank.total_score(row, t, "v2"))
        v2 = min(range(len(cands)), key=lambda k: scores2[k])
        sf.write(out1 / f"{i:02d}.wav", np.asarray(cands[v1]["wav"], np.float32), eng.sr)
        sf.write(out2 / f"{i:02d}.wav", np.asarray(cands[v2]["wav"], np.float32), eng.sr)
        if v1 != v2:
            differ.append(i)
        log.append({"i": i, "v1": v1, "v2": v2, "pause": [c.get("pause_ratio") for c in cands],
                    "wer": [c.get("wer") for c in cands]})
        print(i, "v1", v1, "v2", v2, "pauses", [c.get("pause_ratio") for c in cands], flush=True)
    (ROOT / "eval/ab_rerank.json").write_text(json.dumps({"differ": differ, "rows": log}, indent=1), encoding="utf-8")
    sys.argv = ["eval_nat.py"]
    import eval_nat  # noqa: PLC0415
    eval_nat.ab_page("avaz5-r1", "avaz5-r2", 0, only=differ)
    print("differ", len(differ), "of", len(texts))
    print("JOB-DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
