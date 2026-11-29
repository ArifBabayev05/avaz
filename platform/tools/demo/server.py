"""AzCall Demo: one password-protected web app on one port for the four owner features.

  Mətn → Səs     text -> product voice (proxied to tools/tts-server over its WebSocket, chunk progress) -> WAV
  Səs → Mətn     browser recording / upload -> transcript (+ speaker turns when 2 speakers)      (tools/demo/calls.py)
  Zəng yüklə     call upload (mono or stereo) -> transcript with Operator / Müştəri roles       (tools/demo/calls.py)
  Səsdən səsə    the live agent (tools/live-agent) page and WebSocket, proxied under /live/

Everything heavy goes through ONE job queue (one job at a time, FIFO, visible position + time estimate); a live call
pauses the queue (it needs the CPU and the GPU) and only one live call runs at a time (max AZCALL_DEMO_LIVE_MAX_S).

Apple-GPU discipline: this process never touches MPS (STT/ECAPA run on the CPU). The only Chatterbox process is the
tools/tts-server started by scripts/local/run_demo.sh under scripts/local/with_mps_lock.sh, which holds the machine-wide
lock for the server's whole life (load 30-40 s once instead of per job); the live agent uses that same server
(AZCALL_LIVE_CB_REMOTE). Stopping the demo releases the lock.

Security: shared password (AZCALL_DEMO_PASSWORD, required, >= 8 chars) -> signed HttpOnly session cookie (12 h);
login attempts limited per client IP; every API/WS needs the cookie; POSTs need the X-Demo header (CSRF); upload limit
AZCALL_DEMO_MAX_UPLOAD_MB (50) and 15 min of audio; uploads are deleted right after processing; results live in memory
for an hour and only for the session that made them; logs carry no text, transcripts or file names.

Run: scripts/local/run_demo.sh (all backends) or, with the backends already up,
  AZCALL_DEMO_PASSWORD=... work/venvs/local-ai/bin/python tools/demo/server.py --port 8900
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import sys
import threading
import time
import urllib.parse
import uuid
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# AzCall Studio (ElevenLabs-style UI, tools/studio/public): served at "/" when present - the same files are deployed to
# Cloudflare (tools/studio/worker), which proxies /api, /login, /logout and /live to this server. The old page: /classic.
STUDIO = Path(os.environ.get("AZCALL_STUDIO_DIR", str(ROOT / "tools" / "studio" / "public")))
PUBLIC_PREFIXES = ("/assets/",)
log = logging.getLogger("azcall.demo")


def envf(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


DATA = Path(os.environ.get("AZCALL_DEMO_DIR", str(Path.home() / "AzCallLocal" / "demo"))).expanduser()
UPLOADS = DATA / "uploads"
TTS_URL = os.environ.get("AZCALL_DEMO_TTS_URL", "http://127.0.0.1:8000").rstrip("/")
LIVE_URL = os.environ.get("AZCALL_DEMO_LIVE_URL", "http://127.0.0.1:8095").rstrip("/")
# studio voice choice -> tts-server voice (AZCALL_TTS_VOICES there; "" = its default reference). 2026-10-17: female =
# FLEURS az_az speaker female2 (CC-BY 4.0): DNSMOS 3.38, Claude-judged slips 3.7/100 words (male default ref 4.1). The
# owner's cleaner recordings as the male reference (arif-clean) lifted DNSMOS 2.18 -> 3.19 but doubled slips (8.5), so
# male stays on the default reference. A voice the tts-server lacks is not offered.
STUDIO_VOICES = dict(kv.split("=", 1) for kv in os.environ.get(
    "AZCALL_DEMO_VOICES", "male=,female=female2").split(",") if "=" in kv)
LLM_URL = os.environ.get("AZCALL_DEMO_LLM_URL", "http://127.0.0.1:8181").rstrip("/")
MAX_UPLOAD = int(envf("AZCALL_DEMO_MAX_UPLOAD_MB", 50) * 1024 * 1024)
MAX_TTS_CHARS = int(envf("AZCALL_DEMO_MAX_TTS_CHARS", 600))
# Mətn → Səs: best of N complete takes per chunk, ranked by tts-server (rerank.Scorer: STT WER + duration/prosody).
# Offline eval 2026-10-14: best-of-3 cut STT-WER test/dialogue/long 0.051/0.075/0.094 -> 0.017/0.027/0.040 (fewer
# slurred/swapped sounds) at ~3x the time. The live agent stays at 1 take (latency).
TTS_BEST_OF = max(1, min(5, int(envf("AZCALL_DEMO_TTS_BEST_OF", 3))))
LIVE_MAX_S = envf("AZCALL_DEMO_LIVE_MAX_S", 600)
SESSION_S = envf("AZCALL_DEMO_SESSION_H", 12) * 3600
RESULT_TTL_S = envf("AZCALL_DEMO_RESULT_TTL_S", 3600)
QUEUE_MAX = int(envf("AZCALL_DEMO_QUEUE_MAX", 10))
PER_SESSION_ACTIVE = int(envf("AZCALL_DEMO_PER_SESSION_JOBS", 2))
PER_SESSION_HOURLY = int(envf("AZCALL_DEMO_PER_SESSION_HOURLY", 30))
# Public mode (owner 2026-10-17: MVP open to everyone, no password): every visitor gets an anonymous session cookie, and
# because cookies are free to throw away the limits also count per client IP (the studio Worker passes the viewer's IP).
PUBLIC = os.environ.get("AZCALL_DEMO_PUBLIC", "") in ("1", "true", "yes")
PER_IP_HOURLY = int(envf("AZCALL_DEMO_PER_IP_HOURLY", 20))
PER_IP_DAILY = int(envf("AZCALL_DEMO_PER_IP_DAILY", 60))
LIVE_PER_IP_DAILY = int(envf("AZCALL_DEMO_LIVE_PER_IP_DAILY", 5))
MODEL_IDLE_S = envf("AZCALL_DEMO_MODEL_IDLE_S", 300)
COOKIE = "azcall_demo"


# ---------------------------------------------------------------------------------------------- auth
class Auth:
    def __init__(self, password: str, secret: bytes | None = None) -> None:
        if len(password or "") < 8:
            raise SystemExit("AZCALL_DEMO_PASSWORD is not set (or shorter than 8 characters): refusing to start")
        self._pw = hashlib.sha256(password.encode("utf-8")).digest()
        self._secret = secret or secrets.token_bytes(32)  # per process: a restart logs everyone out
        self._fails: dict[str, deque] = {}

    def check_password(self, given: str) -> bool:
        return hmac.compare_digest(hashlib.sha256((given or "").encode("utf-8")).digest(), self._pw)

    def issue(self, now: float | None = None) -> str:
        sid = secrets.token_urlsafe(12)
        exp = int((now or time.time()) + SESSION_S)
        payload = f"{sid}.{exp}"
        return payload + "." + hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()

    def verify(self, token: str | None, now: float | None = None) -> str | None:
        """-> session id, or None for a missing/forged/expired cookie."""
        try:
            sid, exp, sig = (token or "").split(".")
        except ValueError:
            return None
        good = hmac.new(self._secret, f"{sid}.{exp}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, good) or int(exp) < (now or time.time()):
            return None
        return sid

    def throttled(self, ip: str, now: float | None = None) -> bool:
        """5 failed logins per IP per 10 min (and 30 in total per 10 min, against IP rotation)."""
        now = now or time.time()
        for key in (ip, "*"):
            q = self._fails.setdefault(key, deque())
            while q and q[0] < now - 600:
                q.popleft()
        return len(self._fails[ip]) >= 5 or len(self._fails["*"]) >= 30

    def failed(self, ip: str, now: float | None = None) -> None:
        now = now or time.time()
        self._fails.setdefault(ip, deque()).append(now)
        self._fails.setdefault("*", deque()).append(now)


PROXY_SECRET = os.environ.get("AZCALL_DEMO_PROXY_SECRET", "")


def client_ip(headers, client) -> str:
    # The Cloudflare studio Worker fetches through the tunnel, so CF-Connecting-IP is the Worker's egress address; it
    # forwards the viewer's address in X-AzCall-Client-IP together with the shared X-AzCall-Proxy secret (trusted only
    # then). cloudflared sets CF-Connecting-IP for direct tunnel visitors; locally there is no proxy.
    if PROXY_SECRET and hmac.compare_digest(headers.get("x-azcall-proxy", "").encode(), PROXY_SECRET.encode()):
        forwarded = headers.get("x-azcall-client-ip")
        if forwarded:
            return forwarded
    return headers.get("cf-connecting-ip") or (client.host if client else "?")


# ---------------------------------------------------------------------------------------------- jobs
@dataclass
class Job:
    kind: str                      # tts | stt | call | sts
    owner: str
    params: dict
    ip: str = ""                   # client IP (public mode: per-IP limits)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created: float = field(default_factory=time.time)
    state: str = "queued"          # queued | running | done | error
    stage: str = "Növbədə gözləyir"
    progress: float = 0.0
    estimate_s: float = 30.0
    started: float | None = None
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    audio: bytes | None = None
    upload: Path | None = None

    def view(self, position: int | None, wait_s: float, paused: bool) -> dict:
        now = time.time()
        if self.state == "running" and self.started:
            elapsed = now - self.started
            if self.progress > 0.15:
                remaining = elapsed / self.progress * (1 - self.progress)
            else:
                remaining = max(5.0, self.estimate_s - elapsed)
        elif self.state == "queued":
            remaining = wait_s + self.estimate_s
        else:
            remaining = 0.0
        v = {"id": self.id, "kind": self.kind, "state": self.state, "stage": self.stage,
             "progress": round(self.progress, 3), "remaining_s": round(remaining), "estimate_s": round(self.estimate_s),
             "position": position, "paused_for_live": paused and self.state == "queued",
             "elapsed_s": round(now - (self.started or now)) if self.state == "running" else None}
        if self.state == "done":
            v["result"] = self.result
            v["took_s"] = round((self.finished or now) - (self.started or now), 1)
        if self.state == "error":
            v["error"] = self.error
        return v


class Speed:
    """Running estimates of this Mac's speed (start values = measurements of 2026-10-14, shared/loaded M4)."""

    def __init__(self) -> None:
        self.tts_rtf = 2.6           # wall seconds per second of speech (tts-server, product voice, MPS), one take
        # "Ən aydın" quality: best of TTS_BEST_OF takes + STT ranking; start = ~+85 % per extra take, then learned
        self.tts_rtf_best = round(2.6 * (1 + 0.85 * (TTS_BEST_OF - 1)), 2)
        self.stt_factor = 0.55       # wall seconds per second of audio (STT + speakers, CPU int8)
        self.sts_factor = 2.0        # wall seconds per second of source audio (voice conversion, S3Gen on MPS); learned

    def tts_estimate(self, text: str, best_of: int = 1) -> float:
        audio_s = 0.065 * len(text) + 0.3 * max(1, text.count(".") + text.count("?") + text.count("!"))
        return 3 + audio_s * (self.tts_rtf_best if best_of > 1 else self.tts_rtf)

    def sts_estimate(self, seconds: float) -> float:
        return 6 + seconds * self.sts_factor

    def stt_estimate(self, seconds: float) -> float:
        return 8 + seconds * self.stt_factor

    def update(self, attr: str, value: float) -> None:
        setattr(self, attr, round(0.6 * getattr(self, attr) + 0.4 * value, 3))


class JobQueue:
    def __init__(self, runner) -> None:
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []          # queued job ids, FIFO
        self.running: Job | None = None
        self.runner = runner                # blocking fn(job) in the worker thread
        self.live_active = 0
        self.cond: asyncio.Condition | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
        self.history: dict[str, deque] = {}
        self.speed = Speed()

    def submit(self, job: Job) -> Job:
        ip = getattr(job, "ip", "") or ""
        if PUBLIC and ip:
            hist = self.history.setdefault("ip:" + ip, deque())
            while hist and hist[0] < time.time() - 86400:
                hist.popleft()
            if len(hist) >= PER_IP_DAILY:
                raise PermissionError("Bu gün üçün limitə çatdınız. Sabah yenə yoxlayın.")
            if sum(t > time.time() - 3600 for t in hist) >= PER_IP_HOURLY:
                raise PermissionError("Bir saatda çox iş göndərilib. Bir az sonra yenə yoxlayın.")
        active = [j for j in self.jobs.values() if j.owner == job.owner and j.state in ("queued", "running")]
        if len(active) >= PER_SESSION_ACTIVE:
            raise PermissionError("Sizin artıq işləyən işiniz var. Əvvəlcə o bitsin.")
        if len(self.order) >= QUEUE_MAX:
            raise PermissionError("Növbə doludur. Bir neçə dəqiqədən sonra yenə yoxlayın.")
        h = self.history.setdefault(job.owner, deque())
        while h and h[0] < time.time() - 3600:
            h.popleft()
        if len(h) >= PER_SESSION_HOURLY:
            raise PermissionError("Bir saatda çox iş göndərilib. Bir az sonra yenə yoxlayın.")
        h.append(time.time())
        if PUBLIC and ip:
            self.history["ip:" + ip].append(time.time())
        self.jobs[job.id] = job
        self.order.append(job.id)
        self._notify()
        return job

    def _notify(self) -> None:
        """Wake the worker; callable from the event loop or from any thread."""
        if self.cond is None or self.loop is None:
            return

        async def go():
            async with self.cond:
                self.cond.notify_all()

        self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(go()))

    def position(self, job: Job) -> tuple[int | None, float]:
        if job.id not in self.order:
            return None, 0.0
        i = self.order.index(job.id)
        wait = sum(self.jobs[j].estimate_s for j in self.order[:i])
        if self.running is not None:
            wait += max(0.0, self.running.estimate_s - (time.time() - (self.running.started or time.time())))
        return i + 1, wait

    def view(self, job: Job) -> dict:
        pos, wait = self.position(job)
        return job.view(pos, wait, self.live_active > 0)

    def snapshot(self) -> dict:
        return {"queued": len(self.order), "running": self.running.kind if self.running else None,
                "live_active": self.live_active}

    async def worker(self) -> None:
        self.cond = asyncio.Condition()
        loop = self.loop = asyncio.get_running_loop()
        while True:
            async with self.cond:
                await self.cond.wait_for(lambda: self.order and self.live_active == 0)
                job = self.jobs[self.order.pop(0)]
            self.running = job
            job.state, job.started, job.stage = "running", time.time(), "Başladı"
            try:
                await loop.run_in_executor(self.pool, self.runner, job)
                job.state = "done"
            except Exception as exc:  # noqa: BLE001
                job.state = "error"
                job.error = str(exc) if isinstance(exc, (ValueError, PermissionError, RuntimeError)) else \
                    "Gözlənilməz xəta baş verdi. Yenə cəhd edin."
                log.warning("job %s (%s) failed: %s", job.id, job.kind, type(exc).__name__)
            finally:
                job.finished = time.time()
                self.running = None
                if job.upload is not None:
                    job.upload.unlink(missing_ok=True)  # test calls, but keep the disk clean
                log.info("job %s %s %s in %.1fs (estimate %.0fs)", job.id, job.kind, job.state,
                         job.finished - job.started, job.estimate_s)

    def purge(self) -> None:
        now = time.time()
        for jid, job in list(self.jobs.items()):
            if job.state in ("done", "error") and now - (job.finished or now) > RESULT_TTL_S:
                del self.jobs[jid]


# ---------------------------------------------------------------------------------------------- job runners
def _wav(pcm: bytes, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def _tts_ready() -> bool:
    import urllib.request  # noqa: PLC0415

    try:
        with urllib.request.urlopen(TTS_URL + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - 503 while loading, connection refused while starting
        return False


def run_tts(job: Job, speed: Speed) -> None:
    from websockets.sync.client import connect  # noqa: PLC0415

    url = TTS_URL.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
    # right after start-up the voice model is still loading (~40 s): wait for it instead of failing the job
    deadline = time.time() + 300
    while not _tts_ready():
        if time.time() > deadline:
            raise RuntimeError("Səs modeli hazır deyil. Bir az sonra yenə yoxlayın.")
        job.stage = "Səs modeli yüklənir (bir dəfəlik, ~1 dəqiqə)"
        time.sleep(2)
    job.stage = "Səs hazırlanır"
    parts: list[bytes] = []
    n_chunks = 1
    done: dict = {}
    t0 = time.time()
    with connect(url, max_size=1 << 24, open_timeout=10, close_timeout=2) as ws:
        ws.send(json.dumps({"text": job.params["text"], "id": job.id, "best_of": job.params.get("best_of", 1),
                            "voice": job.params.get("voice", ""),
                            # read every chunk back with STT and re-make it when words are missing (tts-server Config.verify)
                            "verify": os.environ.get("AZCALL_DEMO_TTS_VERIFY", "1") != "0"}))
        pending_chunk = None
        while True:
            msg = ws.recv(timeout=600)
            if isinstance(msg, bytes):
                parts.append(msg)
                if pending_chunk is not None:
                    job.progress = min(0.99, (pending_chunk + 1) / n_chunks)
                    job.stage = f"Səs hazırlanır: {pending_chunk + 1}/{n_chunks} hissə"
                continue
            ev = json.loads(msg)
            if ev.get("type") == "start":
                n_chunks = max(1, len(ev.get("chunks") or [1]))
                job.stage = f"Səs hazırlanır: 0/{n_chunks} hissə"
                job.progress = 0.02
            elif ev.get("type") == "chunk":
                pending_chunk = int(ev.get("index", 0))
            elif ev.get("type") == "done":
                done = ev
                break
            elif ev.get("type") == "error":
                code = ev.get("code")
                if code == 400:
                    raise ValueError("Bu mətndə oxunacaq söz yoxdur (və ya çox uzun söz var).")
                raise RuntimeError("Səs serveri hazır deyil və ya məşğuldur. Bir az sonra yenə yoxlayın.")
    pcm = b"".join(parts)
    audio_s = len(pcm) / 2 / 24000
    wall = time.time() - t0
    job.audio = _wav(pcm)
    job.result = {"audio_s": round(audio_s, 2), "wall_s": round(wall, 1), "chunks": n_chunks,
                  "rtf": round(wall / max(audio_s, 0.1), 2), "normalized_note": None}
    if audio_s > 1 and not done.get("cancelled"):
        speed.update("tts_rtf_best" if job.params.get("best_of", 1) > 1 else "tts_rtf", wall / audio_s)
    job.progress, job.stage = 1.0, "Hazırdır"


def run_audio(job: Job, speed: Speed) -> None:
    sys.path.insert(0, str(HERE))
    import calls  # noqa: PLC0415  (lazy: heavy imports only when the first audio job runs)

    def progress(f: float, msg: str) -> None:
        job.progress, job.stage = f, msg

    t = time.time()
    job.result = calls.process(job.upload, "call" if job.kind == "call" else "stt", progress)
    if job.kind == "call" and os.environ.get("AZCALL_DEMO_BRAIN") == "claude" and job.result.get("turns"):
        job.progress, job.stage = 0.97, "Claude zəngi təhlil edir"
        try:
            job.result["analysis"] = analyze_call(job.result)
        except Exception as exc:  # noqa: BLE001 - the transcript is still useful without the analysis
            log.warning("call analysis failed: %s: %s", type(exc).__name__, str(exc)[:200])
            job.result["analysis_error"] = "Təhlil alınmadı, bir az sonra yenə yoxlayın."
    dur = job.result["audio"]["duration_s"]
    if dur > 5:
        speed.update("stt_factor", max(0.05, (time.time() - t - 3) / dur))


CALL_ANALYSIS_SCHEMA = {"type": "object", "additionalProperties": False, "required": [
    "summary", "customer_intent", "customer_sentiment", "resolved", "operator_score", "operator_strengths",
    "operator_improvements", "next_steps", "risk_flags"], "properties": {
    "summary": {"type": "string"}, "customer_intent": {"type": "string"},
    "customer_sentiment": {"type": "string", "enum": ["müsbət", "neytral", "mənfi", "qarışıq"]},
    "resolved": {"type": "string", "enum": ["bəli", "qismən", "xeyr", "aydın deyil"]},
    "operator_score": {"type": "integer"}, "operator_strengths": {"type": "array", "items": {"type": "string"}},
    "operator_improvements": {"type": "array", "items": {"type": "string"}},
    "next_steps": {"type": "array", "items": {"type": "string"}}, "risk_flags": {"type": "array", "items": {"type": "string"}}}}
CALL_ANALYSIS_SYSTEM = """Sən çağrı mərkəzi keyfiyyət analitikisən. Sənə operator ilə müştəri arasında zəngin avtomatik
transkripti verilir (nitq tanıma ilə; bəzi sözlər səhv ola bilər, rollar bəzən qeyri-dəqiqdir). Azərbaycan dilində, qısa və
konkret yaz. summary: 2-3 cümlə. customer_intent: bir cümlə. operator_score: 1-10 (nəzakət, problemi anlamaq, həll, aydınlıq).
operator_strengths / operator_improvements / next_steps: hər biri 0-4 qısa bənd. risk_flags: şikayət, ləğv riski, hüquqi və ya
şəxsi məlumat təhlükəsi kimi siqnallar (yoxdursa boş). Transkriptdə olmayan faktı uydurma."""


def analyze_call(result: dict) -> dict:
    """Claude (Anthropic API) reads the role-labelled transcript and returns a structured QA analysis in Azerbaijani."""
    import anthropic  # noqa: PLC0415

    key_file = Path(os.environ.get("AZCALL_ANTHROPIC_KEY_FILE", str(DATA / ".anthropic-key"))).expanduser()
    client = anthropic.Anthropic(api_key=key_file.read_text(encoding="utf-8").strip(), timeout=120.0, max_retries=2)
    names = {"operator": "Operator", "customer": "Müştəri"}
    lines = [f"[{int(t['start'] // 60):02d}:{int(t['start'] % 60):02d}] "
             f"{names.get(t.get('role')) or ('Danışan ' + str((t.get('speaker') or 0) + 1))}: {t['text']}"
             for t in result["turns"] if t.get("text")]
    roles = result.get("roles") or {}
    note = f"(Rol qərarının əminliyi: {roles.get('strength', 'none')}; zəng növü: {result['audio']['kind']})"
    msg = client.messages.create(
        model=os.environ.get("AZCALL_DEMO_ANALYSIS_MODEL", "claude-opus-5-5"), max_tokens=8000,
        system=CALL_ANALYSIS_SYSTEM, messages=[{"role": "user", "content": note + "\n\n" + "\n".join(lines)[:60000]}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": CALL_ANALYSIS_SCHEMA}})
    if msg.stop_reason == "refusal":
        raise RuntimeError("refusal")
    text = next((b.text for b in msg.content if b.type == "text"), "")
    out = json.loads(text)
    out["operator_score"] = max(1, min(10, int(out.get("operator_score") or 0) or 1))
    out["model"] = msg.model
    return out


STS_MAX_S = envf("AZCALL_DEMO_STS_MAX_S", 120)


def run_sts(job: Job, speed: Speed) -> None:
    """Səsdən səsə (voice changer): decode the upload, 16 kHz mono WAV -> tts-server POST /vc (the product model's S3Gen
    re-voices the speech: words, timing and intonation of the source, timbre of the product voice) -> WAV 24 kHz."""
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    sys.path.insert(0, str(HERE))
    import calls  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    job.stage, job.progress = "Səs faylı oxunur", 0.05
    audio = calls.load_audio(job.upload)
    if audio.duration > STS_MAX_S + 1:
        raise ValueError(f"Səs çox uzundur ({audio.duration:.0f} san). Səsdən səsə üçün maksimum {STS_MAX_S:.0f} saniyə.")
    pcm = (np.clip(audio.mono, -1, 1) * 32767).astype("<i2").tobytes()
    deadline = time.time() + 300
    while not _tts_ready():
        if time.time() > deadline:
            raise RuntimeError("Səs modeli hazır deyil. Bir az sonra yenə yoxlayın.")
        job.stage = "Səs modeli yüklənir (bir dəfəlik, ~1 dəqiqə)"
        time.sleep(2)
    job.stage, job.progress = "Səs çevrilir", 0.15
    t0 = time.time()
    req = urllib.request.Request(TTS_URL + "/vc", data=_wav(pcm, 16000), headers={"Content-Type": "audio/wav"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            wav = r.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace")
        raise RuntimeError(f"Səs çevrilmədi ({exc.code}): {detail}") from exc
    wall = time.time() - t0
    job.audio = wav
    out_s = (len(wav) - 44) / 2 / 24000
    job.result = {"source_s": round(audio.duration, 2), "audio_s": round(out_s, 2), "wall_s": round(wall, 1),
                  "source_kind": audio.kind}
    if audio.duration > 3:
        speed.update("sts_factor", wall / audio.duration)
    job.progress, job.stage = 1.0, "Hazırdır"


# ---------------------------------------------------------------------------------------------- app
def create_app(auth: Auth, runner=None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    speed = Speed()

    def default_runner(job: Job) -> None:
        if job.kind == "tts":
            run_tts(job, queue.speed)
        elif job.kind == "sts":
            run_sts(job, queue.speed)
        else:
            run_audio(job, queue.speed)

    queue = JobQueue(runner or default_runner)
    queue.speed = speed
    app.state.queue = queue
    app.state.auth = auth
    live_lock = asyncio.Lock()

    @app.on_event("startup")
    async def _start() -> None:
        UPLOADS.mkdir(parents=True, exist_ok=True)
        for stale in UPLOADS.glob("*"):  # leftovers of a crash
            stale.unlink(missing_ok=True)
        asyncio.ensure_future(queue.worker())

        async def janitor():
            while True:
                await asyncio.sleep(60)
                queue.purge()
                if queue.running is None and not queue.order and "calls" in sys.modules:
                    if sys.modules["calls"].unload_if_idle(MODEL_IDLE_S):
                        log.info("STT/ECAPA models unloaded after %.0f s idle", MODEL_IDLE_S)

        asyncio.ensure_future(janitor())

    def session(request: Request) -> str | None:
        sid = getattr(request.state, "sid", None)  # public mode: the anonymous session issued by guard() this request
        return sid or auth.verify(request.cookies.get(COOKIE))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        public = path in ("/login", "/favicon.ico") or path.startswith(PUBLIC_PREFIXES) or (path == "/" and (STUDIO / "index.html").is_file())
        new_cookie = None
        if PUBLIC and session(request) is None:  # open MVP: an anonymous session instead of the password
            new_cookie = auth.issue()
            request.state.sid = auth.verify(new_cookie)
        if not public and session(request) is None:
            if path.startswith("/api/"):
                return JSONResponse({"error": "Giriş tələb olunur."}, status_code=401)
            return RedirectResponse("/login", status_code=303)
        if request.method == "POST" and path.startswith("/api/") and request.headers.get("x-demo") != "1":
            return JSONResponse({"error": "bad request"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if new_cookie:
            secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
            response.set_cookie(COOKIE, new_cookie, max_age=int(SESSION_S), httponly=True, samesite="lax", secure=secure)
        return response

    # ---- login
    @app.get("/login")
    async def login_page(error: str = "") -> HTMLResponse:
        html = (HERE / "static" / "login.html").read_text(encoding="utf-8")
        msg = {"1": "Şifrə səhvdir.", "2": "Çox cəhd oldu. 10 dəqiqə sonra yenə yoxlayın."}.get(error, "")
        return HTMLResponse(html.replace("{{ERROR}}", msg), headers={"Cache-Control": "no-store"})

    @app.post("/login")
    async def login(request: Request):
        ip = client_ip(request.headers, request.client)
        wants_json = "application/json" in request.headers.get("accept", "")  # the studio: JSON instead of redirects
        if auth.throttled(ip):
            if wants_json:
                return JSONResponse({"error": "Çox cəhd oldu. 10 dəqiqə sonra yenə yoxlayın."}, status_code=429)
            return RedirectResponse("/login?error=2", status_code=303)
        body = (await request.body())[:4096].decode("utf-8", "replace")
        given = urllib.parse.parse_qs(body).get("password", [""])[0]
        if not auth.check_password(given):
            auth.failed(ip)
            log.info("login failed")
            if wants_json:
                return JSONResponse({"error": "Şifrə səhvdir."}, status_code=401)
            return RedirectResponse("/login?error=1", status_code=303)
        r = JSONResponse({"ok": True}) if wants_json else RedirectResponse("/", status_code=303)
        secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
        r.set_cookie(COOKIE, auth.issue(), max_age=int(SESSION_S), httponly=True, samesite="lax", secure=secure)
        return r

    @app.post("/logout")
    async def logout():
        r = RedirectResponse("/login", status_code=303)
        r.delete_cookie(COOKIE)
        return r

    @app.get("/")
    async def index() -> HTMLResponse:
        if (STUDIO / "index.html").is_file():  # the studio shows its own login view when /api/status answers 401
            return HTMLResponse((STUDIO / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})
        return await classic()

    @app.get("/assets/{name:path}")
    async def studio_asset(name: str):
        from fastapi.responses import FileResponse  # noqa: PLC0415

        f = (STUDIO / "assets" / name).resolve()
        if not f.is_file() or (STUDIO / "assets").resolve() not in f.parents:
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    @app.get("/classic")
    async def classic() -> HTMLResponse:
        html = (HERE / "static" / "index.html").read_text(encoding="utf-8")
        html = html.replace("{{MAX_TTS_CHARS}}", str(MAX_TTS_CHARS)).replace("{{MAX_UPLOAD_MB}}", str(MAX_UPLOAD >> 20))
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    # ---- status
    async def _tts_voices() -> list[str]:
        """Studio voices whose reference the running tts-server has (GET /health "voices")."""
        import httpx  # noqa: PLC0415

        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                have = set((await c.get(TTS_URL + "/health")).json().get("voices") or [])
        except Exception:  # noqa: BLE001
            return ["male"]
        return [ui for ui, name in STUDIO_VOICES.items() if not name or name in have] or ["male"]

    async def _probe(url: str) -> bool:
        import httpx  # noqa: PLC0415

        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                return (await c.get(url)).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    @app.get("/api/status")
    async def status():
        tts, live, llm, voices = await asyncio.gather(_probe(TTS_URL + "/health"), _probe(LIVE_URL + "/"),
                                                      _probe(LLM_URL + "/v1/models"), _tts_voices())
        if os.environ.get("AZCALL_DEMO_BRAIN") == "claude":  # the agent thinks with Claude (Anthropic API), no local LLM
            llm = True
        return {"tts": tts, "live": live and llm, "llm": llm, "stt": True, "voices": voices, "queue": queue.snapshot(),
                "speed": {"tts_rtf": queue.speed.tts_rtf, "tts_rtf_best": queue.speed.tts_rtf_best, "sts_factor": queue.speed.sts_factor, "stt_factor": queue.speed.stt_factor},
                "limits": {"max_upload_mb": MAX_UPLOAD >> 20, "max_audio_min": 15, "max_tts_chars": MAX_TTS_CHARS,
                           "live_max_min": round(LIVE_MAX_S / 60)}}

    # ---- jobs
    def _submit(job: Job):
        try:
            queue.submit(job)
        except PermissionError as exc:
            if job.upload is not None:
                job.upload.unlink(missing_ok=True)
            return JSONResponse({"error": str(exc)}, status_code=429)
        return queue.view(job)

    @app.post("/api/tts")
    async def tts(request: Request):
        try:
            data = json.loads((await request.body())[:20000])
            text = " ".join(str(data.get("text", "")).split())
            best_of = TTS_BEST_OF if str(data.get("quality", "best")) == "best" else 1
            voice = STUDIO_VOICES.get(str(data.get("voice") or "male"), STUDIO_VOICES.get("male", ""))
        except ValueError:
            return JSONResponse({"error": "bad request"}, status_code=400)
        if not text:
            return JSONResponse({"error": "Mətn boşdur."}, status_code=400)
        if len(text) > MAX_TTS_CHARS:
            return JSONResponse({"error": f"Mətn çox uzundur ({len(text)} simvol). Maksimum {MAX_TTS_CHARS}."},
                                status_code=400)
        job = Job("tts", session(request), {"text": text, "best_of": best_of, "voice": voice},
                  ip=client_ip(request.headers, request.client))
        job.estimate_s = queue.speed.tts_estimate(text, best_of)
        return _submit(job)

    async def _receive_upload(request: Request) -> Path | JSONResponse:
        length = int(request.headers.get("content-length") or 0)
        if length > MAX_UPLOAD:
            return JSONResponse({"error": f"Fayl çox böyükdür (maksimum {MAX_UPLOAD >> 20} MB)."}, status_code=413)
        ext = Path(urllib.parse.unquote(request.headers.get("x-filename", "audio.wav"))).suffix.lower()[:6]
        if ext not in (".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".webm", ".aac", ".mp4", ".amr", ".wma"):
            ext = ".bin"
        UPLOADS.mkdir(parents=True, exist_ok=True)
        path = UPLOADS / f"{uuid.uuid4().hex}{ext}"
        size = 0
        with path.open("wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    f.close()
                    path.unlink(missing_ok=True)
                    return JSONResponse({"error": f"Fayl çox böyükdür (maksimum {MAX_UPLOAD >> 20} MB)."},
                                        status_code=413)
                f.write(chunk)
        if size < 1000:
            path.unlink(missing_ok=True)
            return JSONResponse({"error": "Fayl boşdur."}, status_code=400)
        return path

    def _probe_duration(path: Path) -> float | None:
        try:
            import av  # noqa: PLC0415

            with av.open(str(path)) as c:
                if c.duration:
                    return c.duration / 1_000_000
                s = c.streams.audio[0]
                return float(s.duration * s.time_base) if s.duration else None
        except Exception:  # noqa: BLE001
            return None

    async def _audio_job(request: Request, kind: str):
        got = await _receive_upload(request)
        if isinstance(got, JSONResponse):
            return got
        dur = await asyncio.get_running_loop().run_in_executor(None, _probe_duration, got)
        if dur is None:
            got.unlink(missing_ok=True)
            return JSONResponse({"error": "Bu faylı səs kimi oxumaq olmadı. WAV, MP3, M4A, OGG və ya FLAC göndərin."},
                                status_code=400)
        if dur > 15 * 60 + 1:
            got.unlink(missing_ok=True)
            return JSONResponse({"error": f"Səs çox uzundur ({dur / 60:.1f} dəq). Maksimum 15 dəqiqə."}, status_code=400)
        if kind == "sts" and dur > STS_MAX_S + 1:
            got.unlink(missing_ok=True)
            return JSONResponse({"error": f"Səs çox uzundur ({dur:.0f} san). Səsdən səsə üçün maksimum {STS_MAX_S:.0f} saniyə."},
                                status_code=400)
        job = Job(kind, session(request), {"duration_s": round(dur, 1)}, upload=got,
                  ip=client_ip(request.headers, request.client))
        job.estimate_s = queue.speed.sts_estimate(dur) if kind == "sts" else queue.speed.stt_estimate(dur)
        return _submit(job)

    @app.post("/api/stt")
    async def stt(request: Request):
        return await _audio_job(request, "stt")

    @app.post("/api/sts")
    async def sts(request: Request):
        return await _audio_job(request, "sts")

    @app.post("/api/call")
    async def call(request: Request):
        return await _audio_job(request, "call")

    def _own(request: Request, job_id: str) -> Job | None:
        job = queue.jobs.get(job_id)
        return job if job is not None and job.owner == session(request) else None

    @app.get("/api/jobs/{job_id}")
    async def job_status(request: Request, job_id: str):
        job = _own(request, job_id)
        if job is None:
            return JSONResponse({"error": "Tapılmadı (nəticələr 1 saat saxlanılır)."}, status_code=404)
        return queue.view(job)

    @app.get("/api/jobs/{job_id}/audio")
    async def job_audio(request: Request, job_id: str, download: int = 0):
        job = _own(request, job_id)
        if job is None or job.audio is None:
            return JSONResponse({"error": "Tapılmadı."}, status_code=404)
        headers = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="azcall-ses-{job.id[:6]}.wav"'
        return Response(job.audio, media_type="audio/wav", headers=headers)

    # ---- live agent (page + WebSocket proxy)
    @app.get("/live/")
    async def live_page() -> HTMLResponse:
        html = (ROOT / "tools" / "live-agent" / "index.html").read_text(encoding="utf-8")
        html = html.replace('location.host + "/ws"', 'location.host + "/live/ws"')
        html = html.replace("Kontakt çağrı mərkəzi · operator Arif", "Kontakt.az · operator Arif (sınaq zəngi)")
        html = html.replace('status("Operator zəngi bitdi")', 'status(m.message || "Operator zəngi bitdi")')
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/live")
    async def live_redirect():
        return RedirectResponse("/live/", status_code=307)

    @app.websocket("/live/ws")
    async def live_ws(ws: WebSocket) -> None:
        if auth.verify(ws.cookies.get(COOKIE)) is None:
            await ws.close(code=4401)
            return
        origin = ws.headers.get("origin")
        # behind the Cloudflare studio Worker the Host is the tunnel's, the Origin the studio's: the Worker checks
        # Origin == its own host itself and proves it with the shared secret
        via_proxy = bool(PROXY_SECRET) and hmac.compare_digest(ws.headers.get("x-azcall-proxy", "").encode(), PROXY_SECRET.encode())
        if origin and not via_proxy and urllib.parse.urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=4403)
            return
        await ws.accept()
        if PUBLIC:
            ip = client_ip(ws.headers, ws.client)
            hist = queue.history.setdefault("live:" + ip, deque())
            while hist and hist[0] < time.time() - 86400:
                hist.popleft()
            if len(hist) >= LIVE_PER_IP_DAILY:
                await ws.send_text(json.dumps({"type": "call_end", "reason": "limit",
                                               "message": "Bu gün üçün canlı zəng limitinə çatdınız. Sabah yenə yoxlayın."}))
                await ws.close(code=4429)
                return
            hist.append(time.time())
        if live_lock.locked():
            await ws.send_text(json.dumps({"type": "call_end", "reason": "busy",
                                           "message": "Hazırda başqa canlı zəng gedir. Bir az sonra yoxlayın."}))
            await ws.close(code=4429)
            return
        async with live_lock:
            queue.live_active += 1
            t0 = time.time()
            if queue.running is None and "calls" in sys.modules:
                # 16 GB Mac: give the live agent the RAM of the idle STT/ECAPA models (reloaded by the next job, ~5 s)
                sys.modules["calls"].unload_if_idle(0)
            try:
                await _pump(ws)
            finally:
                queue.live_active -= 1
                queue._notify()
                log.info("live call ended after %.0f s", time.time() - t0)

    async def _pump(ws: WebSocket) -> None:
        from websockets.asyncio.client import connect  # noqa: PLC0415

        target = LIVE_URL.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        try:
            upstream = await connect(target, max_size=1 << 22, open_timeout=10)
        except Exception:  # noqa: BLE001
            await ws.send_text(json.dumps({"type": "call_end", "reason": "unavailable",
                                           "message": "Canlı agent hazır deyil."}))
            await ws.close()
            return

        async def up() -> None:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    await upstream.send(msg["bytes"])
                elif msg.get("text") is not None:
                    await upstream.send(msg["text"])

        async def down() -> None:
            async for msg in upstream:
                if isinstance(msg, bytes):
                    await ws.send_bytes(msg)
                else:
                    await ws.send_text(msg)

        tasks = [asyncio.ensure_future(up()), asyncio.ensure_future(down())]
        try:
            done, _ = await asyncio.wait(tasks, timeout=LIVE_MAX_S, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                try:
                    await ws.send_text(json.dumps({"type": "call_end", "reason": "time_limit",
                                                   "message": "Sınaq zənginin vaxtı bitdi."}))
                except Exception:  # noqa: BLE001
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            await upstream.close()
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(envf("AZCALL_DEMO_PORT", 8900)))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "speechbrain", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    auth = Auth(os.environ.get("AZCALL_DEMO_PASSWORD", ""))
    import uvicorn  # noqa: PLC0415
    from uvicorn.config import WS_PROTOCOLS  # noqa: PLC0415

    ws_impl = "websockets-sansio" if "websockets-sansio" in WS_PROTOCOLS else "auto"
    uvicorn.run(create_app(auth), host=args.host, port=args.port, log_level="warning", access_log=False, ws=ws_impl,
                ws_per_message_deflate=False, proxy_headers=False)


if __name__ == "__main__":
    main()
