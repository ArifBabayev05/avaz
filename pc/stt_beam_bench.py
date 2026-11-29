"""Live STT decoding settings on FLEURS az test (300 clips): beam size vs WER and decode time, with the live agent's
model on CUDA float16. WSL: ~/azcall/venv/bin/python stt_beam_bench.py [--model ~/azcall/models/asr-soup-v124-ct2]
The WSL venv has no pyarrow: extract the clips first on Windows (tts-venv\Scripts\python.exe stt_beam_bench.py --extract)
into eval/fleurs_az_test<limit>.npz, which the WSL run then reads."""
import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def norm(s):
    s = s.replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def extract(limit, cache):
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = pq.read_table(HERE / "eval/fleurs_az_test.parquet").to_pylist()[:limit]
    audio, refs = [], []
    for r in rows:
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        if sr != 16000:
            y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * 16000 / sr)), np.arange(len(y)), y).astype(np.float32)
        audio.append(y)
        refs.append(norm(r["transcription"] if "transcription" in r else r["raw_transcription"]))
    np.savez(cache, audio=np.concatenate(audio), ends=np.cumsum([len(y) for y in audio]),
             refs=np.array(json.dumps(refs, ensure_ascii=False)))
    print(f"extracted {len(refs)} clips -> {cache}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "azcall/models/asr-soup-v124-ct2"))
    ap.add_argument("--beams", default="1,3,5")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--extract", action="store_true", help="only write the clip cache (needs pyarrow)")
    args = ap.parse_args()
    cache = HERE / f"eval/fleurs_az_test{args.limit}.npz"
    if args.extract or not cache.exists():
        extract(args.limit, cache)
        if args.extract:
            return
    import jiwer
    from faster_whisper import WhisperModel

    d = np.load(cache)
    clips = list(zip(np.split(d["audio"], d["ends"][:-1]), json.loads(str(d["refs"]))))
    model = WhisperModel(args.model, device="cuda", compute_type="float16")
    model.transcribe(clips[0][0], language="az", beam_size=1)
    out = {}
    for beam in (int(b) for b in args.beams.split(",")):
        hyps, t0, per = [], time.perf_counter(), []
        for y, _ in clips:
            t1 = time.perf_counter()
            segs, _ = model.transcribe(y, language="az", beam_size=beam, vad_filter=False)
            hyps.append(norm(" ".join(s.text for s in segs)))
            per.append(time.perf_counter() - t1)
        refs = [r for _, r in clips]
        out[f"beam{beam}"] = {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4),
                              "ms_median": round(1000 * float(np.median(per))), "ms_p90": round(1000 * float(np.percentile(per, 90)))}
        print(beam, out[f"beam{beam}"], flush=True)
    (HERE / f"eval/stt_beam_bench_{Path(args.model).name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
