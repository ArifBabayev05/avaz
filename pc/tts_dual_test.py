"""Smoke test of the tts-server's second T3 (AZCALL_TTS_ALT_CKPT / AZCALL_TTS_ALT_VOICES) on Windows, port 8010:
the owner's voice must still come from the product checkpoint, female2 from the alternate one. Each voice says the same
sentences; STT WER and syllables/s per voice are printed (female2 gabbled at ~11 syl/s on the product checkpoint).
Run as a GPU-queue job (it needs the card the public stack normally holds).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / "tts-venv/Scripts/python.exe"
PORT = 8010
TEXTS = ["Salam, xoş gəlmisiniz, sizə necə kömək edə bilərəm?",
         "Kartınız artıq bloklanıb, yeni kart üç iş günü ərzində hazır olacaq.",
         "Sifarişiniz sabah saat on birdən on dördə qədər çatdırılacaq, bu vaxt sizə uyğundur?"]


def main(alt_ckpt: str) -> None:
    out = ROOT / "eval/tts_dual"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "AZCALL_TTS_CKPT": str(ROOT / "models/avaz-5-s1250"), "AZCALL_TTS_REF": str(ROOT / "models/refs/arif.wav"),
           "AZCALL_TTS_VOICES": f"female2={ROOT / 'models/refs/female/female2.wav'}",
           "AZCALL_TTS_ALT_CKPT": str(ROOT / alt_ckpt), "AZCALL_TTS_ALT_VOICES": "female2",
           "AZCALL_TTS_MODEL_DIR": str(ROOT / "models/base-model"),
           "AZCALL_TTS_CODE_DIR": str(ROOT / "project/platform/training/tts/chatterbox"),
           "AZCALL_TTS_DEVICE": "cuda", "AZCALL_TTS_REPETITION_GUARD": "relaxed", "AZCALL_TTS_CACHE_DIR": "off",
           "AZCALL_TTS_STT_MODEL": str(ROOT / "models/stt-azcall-soup-v1v2"), "AZCALL_TTS_STT_DEVICE": "cpu",
           "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    log = open(out / "server.log", "w", encoding="utf-8")
    srv = subprocess.Popen([str(PY), str(ROOT / "project/platform/tools/tts-server/server.py"), "--host", "127.0.0.1",
                            "--port", str(PORT), "--log-level", "warning"], env=env, stdout=log, stderr=log)
    try:
        for _ in range(240):
            try:
                health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).read())
                if health.get("status") == "ready":
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(3)
        print("health:", json.dumps(health, ensure_ascii=False)[:400], flush=True)
        for voice in ("", "female2"):
            for i, text in enumerate(TEXTS):
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/tts", data=json.dumps(
                    {"text": text, **({"voice": voice} if voice else {})}).encode(), headers={"Content-Type": "application/json"})
                t0 = time.time()
                wav = urllib.request.urlopen(req, timeout=180).read()
                p = out / f"{voice or 'owner'}_{i}.wav"
                p.write_bytes(wav)
                print(voice or "owner", i, f"{time.time() - t0:.1f}s", len(wav), "bytes", flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    # scoring after the server is gone (its CUDA context freed)
    sys.path.insert(0, str(ROOT / "project/platform/training/tts/chatterbox"))
    sys.path.insert(0, str(ROOT / "project/platform/training/tts"))
    import jiwer
    from az_tts_text import normalize
    from faster_whisper import WhisperModel
    from prosody_stats import stats
    from rerank import words
    stt = WhisperModel(str(ROOT / "models/stt-azcall-soup-v1v2"), device="cpu", compute_type="int8", cpu_threads=8)
    res = {}
    for voice in ("owner", "female2"):
        wers, pace = [], []
        for i, text in enumerate(TEXTS):
            p = str(out / f"{voice}_{i}.wav")
            hyp = " ".join(s.text for s in stt.transcribe(p, language="az", beam_size=5)[0])
            wers.append(jiwer.wer(words(normalize(text)), words(hyp)))
            st = stats(p, normalize(text)) or {}
            pace.append(st.get("syl_per_s", 0))
        res[voice] = {"wer": round(sum(wers) / len(wers), 3), "syl_per_s": round(sum(pace) / len(pace), 2)}
    print("JOB-RESULT", json.dumps(res))
    if all(r["syl_per_s"] < 9.5 for r in res.values()):
        print("JOB-DONE")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "models/ckpt-avaz7v3")
