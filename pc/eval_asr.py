"""WER/CER of the available Azerbaijani CT2 Whisper variants on the 25 owner clips (owner-question-prosody-v1)."""
import json
import re
import sys
import time
from pathlib import Path

import jiwer
from faster_whisper import WhisperModel

ROOT = Path(r"C:\Users\user\Desktop\Projects\Avaz")
EVAL = ROOT / "eval/AzCallLocal/owner-question-prosody-v1"
MODELS = {
    "base-turbo(public)": ROOT / "models/stt-whisper-turbo-ct2",
    "lora-v1-ckpt600": ROOT / "restore/AzCall/work/azure-mirror/models/azcall-asr-cpu-lora-v1-checkpoint-600-ct2-float16",
    "lora-v2-ckpt600": ROOT / "restore/AzCall/work/azure-mirror/models/azcall-asr-cpu-lora-v2-checkpoint-600-ct2-float16",
    "soup-v124": ROOT / "restore/AzCall/work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16",
    "soup-v1v2": ROOT / "restore/AzCall/work/azure-mirror/models/azcall-asr-soup-v1v2-ct2-float16",
    "ct2-turbo(mirror)": ROOT / "restore/AzCall/work/azure-mirror/models/ct2-turbo",
}
rows = [json.loads(line) for line in (EVAL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(s):
    s = s.replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


refs = [norm(r["text"]) for r in rows]
out = {}
for name, path in MODELS.items():
    if not path.exists():
        continue
    try:
        m = WhisperModel(str(path), device="cuda", compute_type="float16")
    except Exception as e:  # noqa: BLE001
        print(name, "load failed:", str(e)[:120], flush=True)
        continue
    t = time.time()
    hyps = []
    for r in rows:
        segs, _ = m.transcribe(str(EVAL / r["audio"]), language="az", beam_size=5, condition_on_previous_text=False)
        hyps.append(norm(" ".join(s.text for s in segs)))
    out[name] = {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4),
                 "sec": round(time.time() - t, 1), "sample": [(refs[i], hyps[i]) for i in range(3)]}
    print(name, out[name]["wer"], out[name]["cer"], out[name]["sec"], flush=True)
    del m
Path(ROOT / "eval/asr_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

