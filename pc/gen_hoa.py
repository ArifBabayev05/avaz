"""Landing "İnsan, yoxsa Avaz?" game: re-voice the AI clips with the checkpoint that clones other speakers best.

Each AI clip (hoa-aK) says the text of a human clip (hoa-hK, real speech) in that person's voice: the human clip is the
reference, best-of-N rerank (STT WER + prosody), loudness matched to the human clip. Avaz-7 (v3 base + Söhbətgah) voices
non-owner references at a human pace (female2: WER 0.21 vs avaz-5 0.39 at 10.9 syl/s). Writes
public/samples/v2/hoa-aK.wav and points samples.v2.json's humanOrAi entries at them (finalize_landing.py makes the MP3s).

python gen_hoa.py --ckpt models/ckpt-avaz7v3 --best-of 8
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
from cb_models import load_engine, tokenizer_json  # noqa: E402
from rerank import Scorer, synthesize  # noqa: E402

S = ROOT / "project/landing/public/samples"
GEN = {"cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2, "exaggeration": 0.5}


def rms_db(y: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))


def main(ckpt: str, best_of: int) -> None:
    data = json.loads((S / "samples.v2.json").read_text(encoding="utf-8"))
    pairs = {}
    for row in data["humanOrAi"]:
        k = Path(row["src"]).stem[-1]
        pairs.setdefault(k, {})[row["answer"]] = row
    tok = tokenizer_json(ROOT / "models/base-model", "az", ROOT / "eval/tokenizer")
    eng = load_engine(ROOT / "models/base-model", "cuda", Path(ckpt), tok, "az")
    # after torch: ctranslate2 (faster-whisper) loading its cuDNN first breaks torch ("cudnnGetLibConfig")
    from faster_whisper.audio import decode_audio  # noqa: PLC0415  (PyAV: reads the m4a clips without ffmpeg)
    sc = Scorer(ROOT / "models/stt-azcall-soup-v1v2", compute_type="int8", cpu_threads=8)
    refs = ROOT / "models/refs/hoa"
    refs.mkdir(parents=True, exist_ok=True)
    out = S / "v2"
    for k, pair in sorted(pairs.items()):
        if "human" not in pair or "ai" not in pair:
            continue
        human = decode_audio(str(S / Path(pair["human"]["src"]).name), sampling_rate=24000)
        ref = refs / f"h{k}.wav"
        sf.write(ref, human, 24000)
        eng.prepare_conditionals(str(ref), exaggeration=GEN["exaggeration"])
        text = pair["ai"]["text"]
        wav, info = synthesize(eng, normalize(text), language_id="az", best_of=best_of, retries=3, seed=int(k),
                               scorer=sc, gen_kwargs=GEN)
        wav = np.asarray(wav, np.float32)
        wav *= 10 ** ((rms_db(human) - rms_db(wav)) / 20)  # same loudness as the human clip
        wav = np.clip(wav, -0.97, 0.97)
        dst = out / f"hoa-a{k}.wav"
        sf.write(dst, wav, eng.sr)
        pair["ai"]["src"] = f"/samples/v2/{dst.name}"
        ch = info["candidates"][info["chosen"]]
        print("hoa", k, "wer", ch.get("wer"), "s", round(len(wav) / eng.sr, 2), text[:60], flush=True)
    (S / "samples.v2.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("JOB-DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models/ckpt-avaz7v3"))
    ap.add_argument("--best-of", type=int, default=8)
    a = ap.parse_args()
    main(a.ckpt, a.best_of)
