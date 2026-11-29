"""Independent ASR benchmark: public FLEURS Azerbaijani test split (clean read speech, not owner clips)."""
import io
import json
import re
import time
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from faster_whisper import WhisperModel

ROOT = Path(r"C:\Users\user\Desktop\Projects\Avaz")
M = ROOT / "restore/AzCall/work/azure-mirror/models"
MODELS = {
    "base-turbo(public)": ROOT / "models/stt-whisper-turbo-ct2",
    "lora-v1": M / "azcall-asr-cpu-lora-v1-checkpoint-600-ct2-float16",
    "lora-v2": M / "azcall-asr-cpu-lora-v2-checkpoint-600-ct2-float16",
    "soup-v124": M / "azcall-asr-soup-v124-ct2-float16",
    "soup-v1v2": M / "azcall-asr-soup-v1v2-ct2-float16",
}
t = pq.read_table(ROOT / "eval/fleurs_az_test.parquet").to_pylist()
LIMIT = 300
t = t[:LIMIT]


def norm(s):
    s = s.replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


clips = []
for r in t:
    y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        n = int(len(y) * 16000 / sr)
        y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
    clips.append((y, norm(r["transcription"])))
print("clips", len(clips), "hours", round(sum(len(y) for y, _ in clips) / 16000 / 3600, 2), flush=True)
refs = [r for _, r in clips]
out = {}
for name, path in MODELS.items():
    m = WhisperModel(str(path), device="cuda", compute_type="float16")
    t0 = time.time()
    hyps = []
    for y, _ in clips:
        segs, _ = m.transcribe(y, language="az", beam_size=5, condition_on_previous_text=False)
        hyps.append(norm(" ".join(s.text for s in segs)))
    out[name] = {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4), "sec": round(time.time() - t0)}
    print(name, out[name], flush=True)
    del m
(ROOT / "eval/asr_fleurs_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
