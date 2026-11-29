"""Loopback-only, lossless question-prosody collection. No cloud sync or deletion.

python tools/voice-recorder/question_recorder.py --data /absolute/local/output
Every take is immutable; all recordings remain pending acoustic/transcript review.
"""
from __future__ import annotations

import argparse
import array
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid
import wave

HERE = Path(__file__).resolve().parent


def inspect_wav(audio):
    with wave.open(io.BytesIO(audio)) as wav:
        rate, channels, width, n = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
        pcm = wav.readframes(n)
    if channels != 1 or width != 2 or not 16000 <= rate <= 192000 or len(pcm) != n * 2:
        raise ValueError("Yalnız tam, mono PCM16 WAV qəbul olunur")
    duration = n / rate
    if not .6 <= duration <= 30:
        raise ValueError("Yazı 0.6 ilə 30 saniyə arasında olmalıdır")
    samples = array.array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(s) for s in samples) / 32768
    rms = math.sqrt(sum((s / 32768) ** 2 for s in samples) / n)
    clipped = sum(abs(s) >= 32735 for s in samples) / n
    if rms < .003 or peak < .02:
        raise ValueError("Səs çox zəifdir. Mikrofonu yaxınlaşdırıb yenidən yazın")
    if clipped > .001:
        raise ValueError("Səs kəsilir. Mikrofondan bir az uzaqlaşıb yenidən yazın")
    return {"sample_rate": rate, "channels": channels, "sample_width": width,
            "duration": round(duration, 4), "peak": round(peak, 6),
            "rms": round(rms, 6), "clipped_fraction": round(clipped, 7)}


class Collection:
    def __init__(self, data, prompts=HERE / "question_prompts_v1.json"):
        self.data = Path(data)
        self.spec = json.loads(prompts.read_text(encoding="utf-8"))
        self.prompts = {p["id"]: p for p in self.spec["prompts"]}
        if len(self.prompts) != len(self.spec["prompts"]):
            raise ValueError("duplicate prompt IDs")
        self.spec_hash = hashlib.sha256(prompts.read_bytes()).hexdigest()
        self.lock = threading.Lock()
        self.data.mkdir(parents=True, exist_ok=True)
        identity = self.data / "collection.json"
        expected = {"version": self.spec["version"], "prompts_sha256": self.spec_hash}
        if identity.exists() and json.loads(identity.read_text(encoding="utf-8")) != expected:
            raise ValueError("Collection changed; preserve this dataset and choose a fresh output")
        if not identity.exists():
            with identity.open("x", encoding="utf-8") as f:
                json.dump(expected, f, indent=2)
        self.manifest = self.data / "manifest.jsonl"

    def rows(self):
        return [json.loads(s) for s in self.manifest.read_text(encoding="utf-8").splitlines() if s] if self.manifest.exists() else []

    def state(self):
        with self.lock:
            rows = self.rows()
        latest = {r["prompt_id"]: {"id": r["id"], "duration": r["duration"], "sample_rate": r["sample_rate"]} for r in rows}
        return {**self.spec, "prompts_sha256": self.spec_hash, "completed": len(latest),
                "takes": len(rows), "latest": latest, "local_only": True}

    def save(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("capture_settings", {}), dict):
            raise ValueError("Yanlış sorğu formatı")
        if payload.get("consent") is not True:
            raise ValueError("Səsin Avaz təlimi və daxili qiymətləndirməsi üçün istifadəsinə razılıq verin")
        if payload.get("self_checked") is not True:
            raise ValueError("Yazını dinləyib sözləri və təbii danışığı təsdiq edin")
        prompt = self.prompts.get(payload.get("prompt_id"))
        if prompt is None or payload.get("prompts_sha256") != self.spec_hash:
            raise ValueError("Mətn siyahısı dəyişib; səhifəni yeniləyin")
        try:
            audio = base64.b64decode(payload["wav_base64"], validate=True)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("Yanlış audio ötürülüb") from exc
        info = inspect_wav(audio)
        take_id = "oqt-" + uuid.uuid4().hex
        relative = "audio/arif/" + take_id + ".wav"
        row = {"id": take_id, "audio": relative, "audio_sha256": hashlib.sha256(audio).hexdigest(),
               "source": self.spec["version"], "speaker": "arif", "consent": True,
               "consent_scope": "Avaz model training and internal evaluation; no public voice publication",
               "prompt_id": prompt["id"], "text": prompt["text"], "question_type": prompt["type"],
               "context_not_spoken": prompt["context"], "split_group": prompt["group"],
               "planned_split": prompt["split"], "prompts_sha256": self.spec_hash,
               "self_checked": True, "review_status": "pending_acoustic_and_transcript_review",
               "eligible_for_training": False, "original_sample_rate_preserved": True,
               "capture_settings": {k: payload.get("capture_settings", {}).get(k) for k in
                                    ("sampleRate", "channelCount", "echoCancellation", "noiseSuppression", "autoGainControl")},
               "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info}
        with self.lock:
            path = self.data / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(audio)
                f.flush()
                __import__("os").fsync(f.fileno())
            with self.manifest.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                __import__("os").fsync(f.fileno())
        return {"saved": True, "take": take_id, **info}


def handler_for(collection, port):
    class Handler(BaseHTTPRequestHandler):
        def allowed_origin(self):
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            return self.headers.get("Host") in hosts and self.headers.get("Origin", f"http://127.0.0.1:{port}") in {
                "http://" + h for h in hosts}

        def reply(self, body, status=200, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed_origin():
                return self.reply({"error": "Localhost only"}, 403)
            files = {"/": ("questions.html", "text/html; charset=utf-8"),
                     "/question_audio.mjs": ("question_audio.mjs", "text/javascript"),
                     "/question_worklet.js": ("question_worklet.js", "text/javascript"),
                     "/questions.mjs": ("questions.mjs", "text/javascript")}
            if self.path in files:
                filename, mime = files[self.path]
                return self.reply((HERE / filename).read_bytes(), content_type=mime)
            if self.path == "/api/state":
                return self.reply(collection.state())
            if self.path.startswith("/api/audio/"):
                take_id = self.path.removeprefix("/api/audio/")
                with collection.lock:
                    row = next((r for r in collection.rows() if r["id"] == take_id), None)
                if row:
                    return self.reply((collection.data / row["audio"]).read_bytes(), content_type="audio/wav")
            self.reply({"error": "Not found"}, 404)

        def do_POST(self):
            if not self.allowed_origin():
                return self.reply({"error": "Localhost only"}, 403)
            if self.path != "/api/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply({"error": "Unsupported request"}, 400)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError("Audio payload is too large or empty")
                payload = json.loads(self.rfile.read(size))
                self.reply(collection.save(payload))
            except (ValueError, TypeError, KeyError, wave.Error, EOFError) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--prompts", type=Path, default=HERE / "question_prompts_v1.json",
                        help="prompt set JSON (version, instructions, prompts[id, group, type, split, text, context])")
    args = parser.parse_args()
    collection = Collection(args.data, args.prompts)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(collection, args.port))
    print(json.dumps({"url": f"http://127.0.0.1:{args.port}/", "data": str(args.data),
                      "prompts": len(collection.prompts), "cloud_sync": False}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
