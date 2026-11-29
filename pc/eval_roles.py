"""Operator/customer role accuracy of the Studio call analysis on realistic synthetic calls.

Claude-written dialogues (llm/data) are voiced turn by turn: operator = the product voice (arif.wav), customer = another
real speaker reference; mono mix with 0.3-0.7 s gaps, downsampled to 8 kHz telephone band and back. calls.process()
then runs with the lexical role decision and with the Claude role decision; accuracy = share of words whose role is
right (by time overlap with the ground truth)."""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "project/platform/training/tts/chatterbox"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE.parent))
sys.path.insert(0, str(ROOT / "project/platform/tools/demo"))
os.environ.setdefault("AZCALL_DEMO_ECAPA_DIR", str(ROOT / "models/ecapa-voxceleb"))
os.environ.setdefault("AZCALL_DEMO_STT", str(ROOT / "models/stt-azcall-soup-v1v2"))
os.environ.setdefault("AZCALL_DEMO_STT_DEVICE", "cpu")
os.environ.setdefault("AZCALL_ANTHROPIC_KEY_FILE", str(ROOT / "secrets/anthropic.key"))
from az_tts_text import normalize  # noqa: E402
from cb_models import load_engine, tokenizer_json  # noqa: E402
from rerank import synthesize  # noqa: E402

OUT = ROOT / "eval/roles"
OUT.mkdir(parents=True, exist_ok=True)
GEN = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "repetition_penalty": 1.2}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
CUSTOMER_REF = ROOT / "models/refs/female/female2.wav"


def tel(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    y = librosa.resample(x, orig_sr=sr, target_sr=8000)
    return librosa.resample(y, orig_sr=8000, target_sr=16000).astype(np.float32)


def build_calls():
    rows = []
    for name in ("dialogues.jsonl", "dialogues_sync.jsonl"):
        p = ROOT / "llm/data" / name
        if p.exists():
            rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    rnd = random.Random(7)
    rnd.shuffle(rows)
    rows = [r for r in rows if 6 <= len(r["turns"]) <= 10][:N]
    tok = tokenizer_json(ROOT / "models/base-model", "az", ROOT / "eval/tokenizer")
    eng = load_engine(ROOT / "models/base-model", "cuda", ROOT / "models/avaz-5-s1250", tok, "az")
    conds = {}
    for role, ref in (("assistant", ROOT / "models/refs/arif.wav"), ("user", CUSTOMER_REF)):
        eng.prepare_conditionals(str(ref), exaggeration=0.5)
        conds[role] = eng.conds
    calls = []
    for k, d in enumerate(rows):
        segs, truth, t = [], [], 0.0
        for turn in d["turns"]:
            eng.conds = conds[turn["role"]]
            wav, _ = synthesize(eng, normalize(turn["text"]), language_id="az", best_of=1, retries=3, seed=k, gen_kwargs=GEN)
            import librosa
            w16 = librosa.resample(np.asarray(wav, np.float32), orig_sr=eng.sr, target_sr=16000)
            gap = np.zeros(int(16000 * random.Random(k * 31 + len(segs)).uniform(0.3, 0.7)), np.float32)
            segs += [w16, gap]
            truth.append((t, t + len(w16) / 16000, "operator" if turn["role"] == "assistant" else "customer"))
            t += (len(w16) + len(gap)) / 16000
        y = tel(np.concatenate(segs), 16000)
        path = OUT / f"call_{k:02d}.wav"
        sf.write(path, y / max(1e-6, np.abs(y).max()) * 0.8, 16000)
        calls.append((path, truth, d["domain"]))
        print("built", path.name, d["domain"], len(d["turns"]), "turns", flush=True)
    del eng
    return calls


def accuracy(res, truth):
    right = tot = 0
    for tr in res.get("turns", []):
        mid = (tr["start"] + tr["end"]) / 2
        n = max(1, len(str(tr.get("text", "")).split()))
        for s, e, role in truth:
            if s <= mid <= e:
                tot += n
                right += n * (tr.get("role") == role)
    return right / max(1, tot)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    calls = build_calls()
    import calls as studio  # noqa: E402
    summary = {}
    for mode in ("lexical", "claude"):
        os.environ["AZCALL_DEMO_CLAUDE_ROLES"] = "1" if mode == "claude" else "0"
        accs = []
        for path, truth, dom in calls:
            res = studio.process(str(path), mode="call")
            accs.append(accuracy(res, truth))
            print(mode, path.name, dom, round(accs[-1], 3), "speakers", res.get("speakers"), flush=True)
        summary[mode] = round(float(np.mean(accs)), 3)
    print("SUMMARY", json.dumps(summary))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("JOB-DONE")
