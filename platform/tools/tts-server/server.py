#!/usr/bin/env python3
"""AzCall native Azerbaijani TTS server: the product Chatterbox voice over HTTP + WebSocket, for real-time calls.

Product voice (owner blind A/B, 2026-10-13): Chatterbox Multilingual T3 fine-tune az-t3-v4 step 10000, language token
"az", reference work/tts-data/chatterbox-v1/refs/arif.wav, exaggeration 0.5, cfg 0.5, temperature 0.8, native pace.

Pipeline per request: az_tts_text.normalize() -> the chunk rules of scripts/local/tts_say.sh (one chunk per sentence,
long sentences split at commas, every chunk <= 14 words, a piece of <= 3 words spoken together with the next one;
punctuation-only pieces are dropped) -> one model call per chunk with the early-stop retry (output shorter than
0.042 s per character, or implausibly long, is re-generated with the next seed; a take that raises is retried too;
T3 decoding is capped at the longest plausible length so a babbling attempt cannot cost 40 s of GPU) -> 24 kHz 16-bit
mono PCM with 15 ms raised-cosine fades, 180 ms of silence before the first chunk (owner: "start a bit slower"), 300 ms
after a sentence and 150 ms after a comma split, streamed chunk by chunk. Unlike tts_say.sh (best-of-3 + the relaxed
repetition guard, ~3x the GPU time) the live defaults are best-of-1 and chatterbox's stock guard; both are switches.
best_of > 1 (opt-in; the prewarmed fixed phrases use 3) keeps the best of N complete takes, ranked with
training/tts/chatterbox/rerank.Scorer (STT WER + duration + prosody/onset), each take in its own GPU slot.
chatterbox 0.1.7 quirks handled here: texts of <= 5 tokens (a lone letter "ə", "a") crash its alignment analyzer
(short_text_guard: cb_models' fix, or the server's own with an old cb_models), and its punc_norm() upper-cases a
leading "ı" to "I", which the tokenizer then reads as "i" (cb_models.chatterbox_text via ChatterboxSynth.model_text;
off by default since v4 garbles a fixed chunk-initial ı-word more often than it reads it right - AZCALL_TTS_FIX_DOTLESS_I).
Endpoints:
  GET  /health        200 when ready (503 while loading), JSON with device, checkpoint, queue, cache, recent RTF
  POST /tts           {"text": "..."} -> complete audio/wav
  POST /tts/stream    {"text": "..."} -> raw PCM (audio/L16;rate=24000), flushed after every chunk
  WS   /ws            JSON request -> {"type":"start"}, per chunk {"type":"chunk",...} + one binary PCM frame,
                      {"type":"done"}; {"type":"cancel"} stops after the current chunk (barge-in). One connection can
                      carry many requests (no handshake per sentence).
Request options: text, id, seed (0), exaggeration, cfg_weight, temperature, normalize (true), cache (true),
  pause_sentence_ms (300), pause_clause_ms (150), lead_ms (180), max_words (14), keep_clause_comma (false), best_of (1).
One GPU job at a time: every chunk takes a FIFO slot, so concurrent calls interleave chunk by chunk; more than
AZCALL_TTS_MAX_QUEUE waiting chunks -> 503 busy. Chunk audio is cached in memory + on disk (LRU, keyed by checkpoint,
reference, front-end switches, repetition guard, parameters, seed, normalised chunk text and quality tier = best_of;
a request is served by a take of its tier or better), so fixed phrases cost no GPU after the first time.
Env: AZCALL_TTS_CKPT (best/ dir, default work/tts-eval/ckpt-az-t3-v4-best), AZCALL_TTS_REF, AZCALL_TTS_MODEL_DIR
  (base model files, default HF cache), AZCALL_TTS_CODE_DIR (cb_models.py + az_tts_text.py, default
  training/tts/chatterbox), AZCALL_TTS_DEVICE (auto: cuda > mps > cpu), AZCALL_TTS_LANG (az),
  AZCALL_TTS_EXAGGERATION / _CFG / _TEMPERATURE / _REPETITION_PENALTY (0.5 / 0.5 / 0.8 / 1.2), AZCALL_TTS_RETRIES (4),
  AZCALL_TTS_REPETITION_GUARD (upstream | relaxed: cb_models.set_repetition_guard, the same rule as tts_say.sh;
  default upstream; the old AZCALL_TTS_EOS_FIX=1 means relaxed), AZCALL_TTS_FIX_DOTLESS_I (default
  AZCALL_CB_FIX_DOTLESS_I, i.e. 0: see cb_models.dotless_i_fix_default), AZCALL_TTS_MAX_WORD_CHARS
  (64: a longer "word" after normalisation is rejected with 400 instead of burning GPU time),
  AZCALL_TTS_MAX_WORDS (14), AZCALL_TTS_CACHE_DIR (default ~/AzCallLocal/tts-server-cache; "off" disables disk),
  AZCALL_TTS_CACHE_MB (memory, 128), AZCALL_TTS_DISK_CACHE_MB (1024), AZCALL_TTS_TOKEN (require
  "Authorization: Bearer <token>"; set it whenever the port is reachable from the internet), AZCALL_TTS_MAX_QUEUE (16),
  AZCALL_TTS_MAX_CHARS (2000), AZCALL_TTS_PREWARM (text file, one phrase per line, synthesised into the cache in idle
  time after start-up), AZCALL_TTS_PREWARM_BEST_OF (3), AZCALL_TTS_BEST_OF (1), AZCALL_TTS_STT_MODEL (CT2 dir for the
  best-of-N WER rerank; default the repo's soup-v124 model when present), AZCALL_TTS_LEAD_MS (180).
Usage: python tools/tts-server/server.py [--host 127.0.0.1] [--port 8000] [--fake]
  On this Mac: scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/tts-server/server.py  (holds the
  Apple-GPU lock for the server's whole lifetime). --fake serves a model-free tone backend (protocol tests).
"""
# no `from __future__ import annotations`: FastAPI must resolve the Request/WebSocket annotations of the endpoints,
# which are imported inside create_app() so the module imports without FastAPI (tests, Colab before pip).
import argparse
import asyncio
import contextlib
import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
import wave
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import AsyncIterator, Callable

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TQDM_DISABLE", "1")  # the T3 sampling loop draws a progress bar for every chunk

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SR = 24000  # Chatterbox S3Gen output rate; the stream is 24 kHz 16-bit mono PCM (same as the live agent's Azure path)
MIN_S_PER_CHAR = 0.042  # early-stop threshold (synth_local.py): good outputs never go below 0.046 s/char
EXPECTED_S_PER_CHAR = 0.058  # median of 349 scored v2-v4 outputs (work/tts-eval, 2026-10-14)
MAX_S_PER_CHAR, MAX_S_BASE = 0.15, 2.0  # longest plausible output (observed max 0.096 s/char + fixed silences)
TOKENS_PER_S = 25  # S3 speech tokens per second of audio
FADE_MS = 15.0  # raised-cosine fade at both ends of every chunk (cb_models.add_lead_in)
MAX_CHUNK_CHARS = 360  # a longer chunk is split at words: 0.042 s/char must stay below the 1000-token (40 s) T3 cap
SHORT_TEXT_TOKENS = 5  # chatterbox's analyzer reads A[:, :-5]: texts of <= 5 tokens (sot + [az] + 2 + eot) crash it
MAX_BEST_OF = 5
REPETITION_GUARDS = ("upstream", "relaxed")
log = logging.getLogger("azcall.tts")


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def envf(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# ------------------------------------------------------------------------------------------------ text -> chunks
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CLAUSE_END = re.compile(r"(?<=,)\s+")


@dataclass
class Chunk:
    text: str
    gap_ms: int  # silence appended after this chunk (0 for the last one)
    kind: str = "sentence"  # boundary after the chunk: sentence | clause


def word_count(text: str) -> int:
    return len(text.split())


def has_speech(text: str) -> bool:
    """Something to say: a letter or a digit. "...", "?!" or '""' alone would reach the model as a lone "." (and
    crash chatterbox's alignment analyzer); they are dropped."""
    return any(ch.isalnum() for ch in text)


def cap_chars(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """A piece longer than max_chars characters -> halves at word boundaries until every part fits (or is one word)."""
    words = text.split()
    if len(text) <= max_chars or len(words) < 2:
        return [text]
    half = len(words) // 2
    return cap_chars(" ".join(words[:half]), max_chars) + cap_chars(" ".join(words[half:]), max_chars)


def _balanced(words: list[str], max_words: int) -> list[str]:
    """A comma-less run longer than max_words -> near-equal word groups (12 + 12, not 14 + 10)."""
    n = math.ceil(len(words) / max_words)
    size = math.ceil(len(words) / n)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def split_sentence(sentence: str, max_words: int) -> list[str]:
    """One sentence -> pieces of <= max_words, cut at commas first (as scripts/local/tts_say.sh), words last."""
    if word_count(sentence) <= max_words:
        return [sentence]
    pieces: list[str] = []
    cur: list[str] = []
    for clause in CLAUSE_END.split(sentence):
        cw = clause.split()
        if not cw:
            continue
        if len(cw) > max_words:
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces += _balanced(cw, max_words)
            continue
        if cur and len(cur) + len(cw) > max_words:
            pieces.append(" ".join(cur))
            cur = []
        cur += cw
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def plan_chunks(text: str, max_words: int = 14, short_words: int = 3, pause_sentence_ms: int = 300,
                pause_clause_ms: int = 150, keep_clause_comma: bool = False,
                max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Normalised text -> model-sized chunks, the rules of scripts/local/tts_say.sh: every sentence is its own chunk
    (0.3 s pause after it); a sentence over max_words is cut at commas (0.15 s pause), a comma-less run at word
    boundaries; a piece of <= short_words words ("hə, tapdım.") is spoken together with the next piece when the pair
    still fits (a 1-3 word chunk alone sounds clipped, and every call has a fixed cost). The comma ending a clause
    chunk is dropped like in tts_say.sh (the model then closes the clause as a sentence); keep_clause_comma=True keeps
    it (continuing intonation, not yet A/B-tested). Pieces without a letter or digit ("...", "?") are dropped, and a
    piece over max_chars characters is split at words (see MAX_CHUNK_CHARS)."""
    units: list[list[str]] = []
    for sentence in SENTENCE_END.split(" ".join(text.split())):
        sentence = sentence.strip()
        if not sentence:
            continue
        parts = [q for p in split_sentence(sentence, max_words) for q in cap_chars(p, max_chars)]
        if not keep_clause_comma:
            parts = [p.rstrip(" ,") for p in parts]
        parts = [p for p in parts if has_speech(p)]
        units += [[p, "clause" if j < len(parts) - 1 else "sentence"] for j, p in enumerate(parts)]
    merged: list[list[str]] = []
    carry = None  # a tiny piece waiting to be prepended to the next one ("hə, tapdım." + the sentence after it)
    for unit in units:
        if carry is not None:
            if word_count(carry[0]) + word_count(unit[0]) <= max_words:
                unit = [f"{carry[0]} {unit[0]}", unit[1]]
            else:
                merged.append(carry)
            carry = None
        if word_count(unit[0]) <= short_words:
            carry = unit
            continue
        merged.append(unit)
    if carry is not None:  # a tiny last piece joins the one before it
        if merged and word_count(merged[-1][0]) + word_count(carry[0]) <= max_words:
            merged[-1] = [f"{merged[-1][0]} {carry[0]}", carry[1]]
        else:
            merged.append(carry)
    chunks = [Chunk(t, pause_sentence_ms if kind == "sentence" else pause_clause_ms, kind) for t, kind in merged]
    if chunks:
        chunks[-1].gap_ms = 0
    return chunks


# ------------------------------------------------------------------------------------------------ retry policy
def max_audio_s(n_chars: int) -> float:
    return MAX_S_BASE + MAX_S_PER_CHAR * n_chars


def token_cap(n_chars: int) -> int:
    """T3 max_new_tokens for a chunk: the longest plausible output + 0.4 s (engine.generate hardcodes 1000 = 40 s)."""
    return min(1000, int(math.ceil(TOKENS_PER_S * max_audio_s(n_chars))) + 10)


def judge(duration_s: float, n_chars: int) -> str:
    if duration_s < MIN_S_PER_CHAR * n_chars:
        return "short"  # early EOS: the model stopped before the end of the text
    if duration_s > max_audio_s(n_chars):
        return "long"  # babbling / repetition until the token cap
    return "ok"


def length_error(duration_s: float, n_chars: int) -> float:
    """Distance (log ratio) from the expected 0.058 s/char: picks the least bad take when none passes judge()."""
    return abs(math.log(max(duration_s, 1e-3) / max(EXPECTED_S_PER_CHAR * n_chars, 1e-3)))


VC_SR_IN = 16000
VC_WINDOW_S = float(os.environ.get("AZCALL_TTS_VC_WINDOW_S", 20.0))   # S3 tokenizer / S3Gen work best on <= ~30 s
VC_MAX_S = float(os.environ.get("AZCALL_TTS_VC_MAX_S", 120.0))


def split_for_vc(audio16: np.ndarray, window_s: float = VC_WINDOW_S, sr: int = VC_SR_IN) -> list[np.ndarray]:
    """Cut long 16 kHz audio into pieces of <= window_s at the quietest 20 ms frame in the last third of each window."""
    n, win = len(audio16), int(window_s * sr)
    if n <= win:
        return [audio16]
    pieces, start, frame = [], 0, int(0.02 * sr)
    while n - start > win:
        lo, hi = start + int(win * 2 / 3), start + win
        seg = audio16[lo:hi]
        k = max(1, len(seg) // frame)
        energy = (seg[: k * frame].reshape(k, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        pieces.append(audio16[start:cut])
        start = cut
    pieces.append(audio16[start:])
    return [p for p in pieces if len(p) > 0.2 * sr]


def join_vc(parts: list[np.ndarray], sr: int = SR, fade_ms: float = 10.0) -> np.ndarray:
    if not parts:
        return np.zeros(0, dtype=np.float32)
    f = int(sr * fade_ms / 1000)
    out = []
    for p in parts:
        p = p.copy()
        if len(p) > 2 * f and f:
            p[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            p[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        out.append(p)
    return np.concatenate(out).astype(np.float32)


def synth_with_retry(generate: Callable[[str, int], np.ndarray], text: str, seed: int, retries: int,
                     sr: int = SR) -> tuple[np.ndarray, dict]:
    """generate(text, seed) with the early-stop retry of synth_local.py / the live agent: next seed while the output
    is implausibly short (or long) or the call raised. When every attempt fails, the attempt closest to the expected
    length is kept; when every attempt raised, the last exception is re-raised."""
    best, best_err, best_verdict, durations, errors, last_exc = None, float("inf"), None, [], [], None
    for attempt in range(retries + 1):
        try:
            wav = generate(text, seed + attempt)
        except Exception as exc:  # noqa: BLE001 - one bad take (or a model bug on odd input) must not fail the chunk
            log.warning("take failed (seed %d, %r): %s: %s", seed + attempt, text[:60], type(exc).__name__, exc)
            errors.append(f"{type(exc).__name__}: {exc}"[:200])
            durations.append(None)
            last_exc = exc
            continue
        duration = len(wav) / sr
        durations.append(round(duration, 2))
        verdict = judge(duration, len(text))
        if verdict == "ok":
            meta = {"attempts": attempt + 1, "verdict": "ok", "durations": durations, "seed": seed + attempt}
            return wav, {**meta, "errors": errors} if errors else meta
        err = length_error(duration, len(text))
        if err < best_err:
            best, best_err, best_verdict = wav, err, verdict
    if best is None:
        raise last_exc
    meta = {"attempts": retries + 1, "verdict": best_verdict, "durations": durations}
    return best, {**meta, "errors": errors} if errors else meta


# ------------------------------------------------------------------------------------------------ audio helpers
def word_error_rate(ref: list[str], hyp: list[str]) -> float:
    """Word-level Levenshtein distance / len(ref) (1.0 for an empty read-back, 0.0 for an empty reference)."""
    if not ref:
        return 0.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def to_pcm16(wav: np.ndarray, fade_ms: float = FADE_MS, sr: int = SR) -> bytes:
    """float waveform -> 16-bit PCM with the raised-cosine fade-in/out of cb_models.add_lead_in (no click at joins)."""
    x = np.asarray(wav, dtype=np.float32).copy()
    n = int(sr * fade_ms / 1000)
    if n > 1 and len(x) > 4 * n:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def silence(ms: float, sr: int = SR) -> bytes:
    return b"\x00\x00" * int(sr * max(ms, 0) / 1000)


def wav_bytes(pcm: bytes, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def pcm_seconds(pcm: bytes, sr: int = SR) -> float:
    return len(pcm) / 2 / sr


# ------------------------------------------------------------------------------------------------ cache
class AudioCache:
    """LRU cache of chunk PCM: memory (OrderedDict, byte budget) in front of a disk directory (byte budget, oldest
    mtime evicted first; a hit refreshes the mtime). Thread-safe; values are raw 16-bit PCM bytes."""

    def __init__(self, mem_bytes: int = 128 << 20, disk_dir: str | Path | None = None, disk_bytes: int = 1 << 30):
        self.mem_bytes, self.disk_bytes = mem_bytes, disk_bytes
        self.mem: OrderedDict[str, bytes] = OrderedDict()
        self.mem_used = 0
        self.disk = Path(disk_dir) if disk_dir else None
        self.lock = threading.Lock()
        self.hits = {"mem": 0, "disk": 0}
        self.misses = 0
        self.disk_used = 0
        if self.disk is not None:
            self.disk.mkdir(parents=True, exist_ok=True)
            self.disk_used = sum(p.stat().st_size for p in self.disk.glob("*/*.pcm"))

    @staticmethod
    def key(**parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.disk / key[:2] / f"{key}.pcm"

    def _mem_put(self, key: str, pcm: bytes) -> None:
        if len(pcm) > self.mem_bytes:
            return
        old = self.mem.pop(key, None)
        if old is not None:
            self.mem_used -= len(old)
        self.mem[key] = pcm
        self.mem_used += len(pcm)
        while self.mem_used > self.mem_bytes:
            _, dropped = self.mem.popitem(last=False)
            self.mem_used -= len(dropped)

    def get(self, key: str) -> bytes | None:
        return self.get_first([key])[1]

    def get_first(self, keys: list[str]) -> tuple[str | None, bytes | None]:
        """The first of `keys` that is cached (memory, then disk) -> (key, pcm); one miss is counted when none is."""
        with self.lock:
            for key in keys:
                pcm = self.mem.get(key)
                if pcm is not None:
                    self.mem.move_to_end(key)
                    self.hits["mem"] += 1
                    return key, pcm
                if self.disk is not None:
                    path = self._path(key)
                    try:
                        pcm = path.read_bytes()
                        os.utime(path)
                    except OSError:
                        pcm = None
                    if pcm is not None:
                        self._mem_put(key, pcm)
                        self.hits["disk"] += 1
                        return key, pcm
            self.misses += 1
            return None, None

    def put(self, key: str, pcm: bytes) -> None:
        with self.lock:
            self._mem_put(key, pcm)
            if self.disk is None:
                return
            path = self._path(key)
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            existed = path.stat().st_size if path.exists() else 0
            tmp.write_bytes(pcm)
            os.replace(tmp, path)
            self.disk_used += len(pcm) - existed
            if self.disk_used > self.disk_bytes:
                self._evict_disk()

    def _evict_disk(self) -> None:
        files = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in self.disk.glob("*/*.pcm")))
        total = sum(size for _, size, _ in files)
        for _, size, path in files:
            if total <= 0.9 * self.disk_bytes:
                break
            with contextlib.suppress(OSError):
                path.unlink()
                total -= size
        self.disk_used = total

    def stats(self) -> dict:
        with self.lock:
            return {"mem_items": len(self.mem), "mem_mb": round(self.mem_used / 2**20, 1),
                    "disk_mb": round(self.disk_used / 2**20, 1) if self.disk else None,
                    "disk_dir": str(self.disk) if self.disk else None, "hits": dict(self.hits), "misses": self.misses}


# ------------------------------------------------------------------------------------------------ backends
@dataclass(frozen=True)
class Params:
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.8
    repetition_penalty: float = 1.2
    seed: int = 0
    cfm_steps: int = 0  # S3Gen flow-matching steps; 0 = chatterbox default (10). 5 measured 2026-10-16: same STT read-back,
    #                     S3Gen 1.44 -> 0.79 s per 3.9 s of speech (the live agent asks for it; the studio keeps 10)
    voice: str = ""     # "" = the server's reference (AZCALL_TTS_REF); else a name from AZCALL_TTS_VOICES


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in ("1", "true", "yes", "on")


def repetition_guard_from_env() -> str:
    mode = env("AZCALL_TTS_REPETITION_GUARD", "").strip().lower()
    if not mode:  # AZCALL_TTS_EOS_FIX=1 was the first name of the relaxed rule in this server
        mode = "relaxed" if env_bool("AZCALL_TTS_EOS_FIX", False) else "upstream"
    if mode not in REPETITION_GUARDS:
        raise ValueError(f"AZCALL_TTS_REPETITION_GUARD must be one of {REPETITION_GUARDS}, not {mode!r}")
    return mode


@dataclass
class Config:
    ckpt: str = field(default_factory=lambda: env("AZCALL_TTS_CKPT", str(ROOT / "work/tts-eval/ckpt-az-t3-v4-best")))
    ref: str = field(default_factory=lambda: env("AZCALL_TTS_REF", str(ROOT / "work/tts-data/chatterbox-v1/refs/arif.wav")))
    # more voices for the same model: "name=ref.wav,name2=ref2.wav" (e.g. the female voice); request field "voice"
    voices: dict = field(default_factory=lambda: dict(
        kv.split("=", 1) for kv in env("AZCALL_TTS_VOICES", "").split(",") if "=" in kv))
    # a second T3 for some voices (same base S3Gen / voice encoder / tokenizer): the product checkpoint is tuned to the
    # owner's voice and gabbles with others (female2: 10.9 syl/s, WER 0.39), a multi-speaker run voices them better
    # (Avaz-7: 7.9 syl/s, WER 0.21). AZCALL_TTS_ALT_CKPT=<best/ dir>, AZCALL_TTS_ALT_VOICES=female2,female0
    alt_ckpt: str = field(default_factory=lambda: env("AZCALL_TTS_ALT_CKPT", ""))
    alt_voices: frozenset = field(default_factory=lambda: frozenset(
        v.strip() for v in env("AZCALL_TTS_ALT_VOICES", "").split(",") if v.strip()))
    model_dir: str = field(default_factory=lambda: env("AZCALL_TTS_MODEL_DIR", ""))
    code_dir: str = field(default_factory=lambda: env("AZCALL_TTS_CODE_DIR", str(ROOT / "training/tts/chatterbox")))
    device: str = field(default_factory=lambda: env("AZCALL_TTS_DEVICE", "auto"))
    lang: str = field(default_factory=lambda: env("AZCALL_TTS_LANG", "az"))
    params: Params = field(default_factory=lambda: Params(
        envf("AZCALL_TTS_EXAGGERATION", 0.5), envf("AZCALL_TTS_CFG", 0.5), envf("AZCALL_TTS_TEMPERATURE", 0.8),
        envf("AZCALL_TTS_REPETITION_PENALTY", 1.2)))
    retries: int = field(default_factory=lambda: int(envf("AZCALL_TTS_RETRIES", 4)))
    # content check ("verify"): every chunk is transcribed by the STT scorer and re-made (new seed, up to verify_retries
    # more takes, the best kept) while its WER against the chunk text is above verify_max_wer. Duration checks cannot see
    # a chunk the model left out with a plausible length (owner A/B 2026-10-17: "Qalıq borcunuz ... qəpikdir" and "İndi
    # sizinləyəm, buyurun" were silently missing). Request field "verify"; default AZCALL_TTS_VERIFY (off).
    verify: bool = field(default_factory=lambda: env_bool("AZCALL_TTS_VERIFY", False))
    verify_max_wer: float = field(default_factory=lambda: envf("AZCALL_TTS_VERIFY_MAX_WER", 0.34))
    verify_retries: int = field(default_factory=lambda: int(envf("AZCALL_TTS_VERIFY_RETRIES", 3)))
    max_words: int = field(default_factory=lambda: int(envf("AZCALL_TTS_MAX_WORDS", 14)))
    cache_dir: str = field(default_factory=lambda: env("AZCALL_TTS_CACHE_DIR", str(Path.home() / "AzCallLocal/tts-server-cache")))
    cache_mb: float = field(default_factory=lambda: envf("AZCALL_TTS_CACHE_MB", 128))
    disk_cache_mb: float = field(default_factory=lambda: envf("AZCALL_TTS_DISK_CACHE_MB", 1024))
    token: str = field(default_factory=lambda: env("AZCALL_TTS_TOKEN", ""))
    max_queue: int = field(default_factory=lambda: int(envf("AZCALL_TTS_MAX_QUEUE", 16)))
    max_chars: int = field(default_factory=lambda: int(envf("AZCALL_TTS_MAX_CHARS", 2000)))
    max_word_chars: int = field(default_factory=lambda: int(envf("AZCALL_TTS_MAX_WORD_CHARS", 64)))
    prewarm: str = field(default_factory=lambda: env("AZCALL_TTS_PREWARM", ""))
    prewarm_best_of: int = field(default_factory=lambda: int(envf("AZCALL_TTS_PREWARM_BEST_OF", 3)))
    best_of: int = field(default_factory=lambda: int(envf("AZCALL_TTS_BEST_OF", 1)))
    stt_model: str = field(default_factory=lambda: env("AZCALL_TTS_STT_MODEL", str(
        ROOT / "work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16")))
    lead_ms: float = field(default_factory=lambda: envf("AZCALL_TTS_LEAD_MS", 180))
    repetition_guard: str = field(default_factory=repetition_guard_from_env)
    # default off since 2026-10-14 (was on): on v4 the fixed first-letter ı garbles the word more often than the stock
    # "i" reading (cb_models.dotless_i_fix_default); AZCALL_CB_FIX_DOTLESS_I is the one switch shared with every path
    fix_dotless_i: bool = field(default_factory=lambda: env_bool("AZCALL_TTS_FIX_DOTLESS_I",
                                                                 env_bool("AZCALL_CB_FIX_DOTLESS_I", False)))
    warmup_text: str = "Salam, sizə necə kömək edə bilərəm?"


def apply_repetition_guard(mode: str) -> str:
    """The repeated-speech-token rule that may force EOS, set through cb_models.set_repetition_guard: one implementation
    shared with tts_say.sh, synth_local.py and rerank.py, so an owner A/B of the rule covers exactly what is served.
    upstream = chatterbox 0.1.7 (EOS as soon as a speech token repeats twice, anywhere: most raw early stops); relaxed =
    only once the text is read, or after a 25-token stuck run. Process-wide. An old cb_models without the function (an
    old Drive copy) can only run upstream."""
    if mode not in REPETITION_GUARDS:
        raise ValueError(f"repetition guard must be one of {REPETITION_GUARDS}, not {mode!r}")
    try:
        from cb_models import set_repetition_guard  # noqa: PLC0415
    except ImportError as exc:
        if mode == "upstream":
            return mode
        raise RuntimeError("AZCALL_TTS_REPETITION_GUARD=relaxed needs cb_models.set_repetition_guard: update "
                           "training/tts/chatterbox (Drive tts/code/)") from exc
    set_repetition_guard(mode)
    SHORT_TEXT_GUARD["mode"] = mode
    return mode


SHORT_TEXT_GUARD = {"mode": "upstream", "max_run": 25, "after_complete_run": 3}  # the cb_models relaxed numbers


def install_short_text_guard() -> bool:
    """chatterbox 0.1.7 AlignmentStreamAnalyzer.step() evaluates A[completed_at:, :-5].max(dim=1) once the text is read,
    which raises IndexError when the text has <= 5 tokens (sot, [az], "ə", ".", eot: any lone letter; measured: a 500
    on "ə", "ı", "a"). T3.inference looks the analyzer class up in its module on every call, so a factory there hands
    such texts a subclass whose step() keeps the upstream bookkeeping and rules minus that one (a 1-2 character text
    has no earlier tokens to repeat); the repeated-token rule follows SHORT_TEXT_GUARD["mode"]. Longer texts get the
    stock class (with whatever cb_models patched into it), so their output is unchanged. Idempotent."""
    import torch  # noqa: PLC0415
    from chatterbox.models.t3 import t3 as t3_module  # noqa: PLC0415
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer as Analyzer  # noqa: PLC0415

    if getattr(t3_module.AlignmentStreamAnalyzer, "_azcall_short_text_guard", False):
        return True

    class ShortTextAnalyzer(Analyzer):
        def step(self, logits, next_token=None):
            i, j = self.text_tokens_slice
            attn = torch.stack(self.last_aligned_attns).mean(dim=0)
            chunk = (attn[j:, i:j] if self.curr_frame_pos == 0 else attn[:, i:j]).clone().cpu()
            chunk[:, self.curr_frame_pos + 1:] = 0  # monotonic, as upstream
            self.alignment = torch.cat((self.alignment, chunk), dim=0)
            A = self.alignment
            T, S = A.shape
            position = int(chunk[-1].argmax())
            if -4 < position - self.text_position < 7:
                self.text_position = position
            self.complete = self.complete or self.text_position >= S - 3
            if self.complete and self.completed_at is None:
                self.completed_at = T
            long_tail = self.complete and float(A[self.completed_at:, -3:].sum(dim=0).max()) >= 5  # 200 ms tail
            if next_token is not None:
                token = int(next_token.view(-1)[0].item()) if isinstance(next_token, torch.Tensor) else int(next_token)
                self.generated_tokens = (self.generated_tokens + [token])[-8:]
                self._azcall_run = self.__dict__.get("_azcall_run", 0) + 1 if token == self.__dict__.get("_azcall_last") else 1
                self._azcall_last = token
            run = self.__dict__.get("_azcall_run", 0)
            if SHORT_TEXT_GUARD["mode"] == "relaxed":
                repetition = run >= SHORT_TEXT_GUARD["max_run"] or (self.complete and run >= SHORT_TEXT_GUARD["after_complete_run"])
            else:
                repetition = len(self.generated_tokens) >= 3 and len(set(self.generated_tokens[-2:])) == 1
            if long_tail or repetition:
                logits = -(2 ** 15) * torch.ones_like(logits)
                logits[..., self.eos_idx] = 2 ** 15
            self.curr_frame_pos += 1
            return logits

    def make_analyzer(tfmr, queue, text_tokens_slice, *args, **kwargs):
        i, j = text_tokens_slice
        cls = ShortTextAnalyzer if j - i <= SHORT_TEXT_TOKENS else Analyzer
        return cls(tfmr, queue, text_tokens_slice, *args, **kwargs)

    make_analyzer._azcall_short_text_guard = True
    make_analyzer.short_cls, make_analyzer.stock_cls = ShortTextAnalyzer, Analyzer
    t3_module.AlignmentStreamAnalyzer = make_analyzer
    return True


def short_text_guard() -> str:
    """Make texts of <= 5 tokens safe, with one implementation: cb_models (since 2026-10-14) wraps the analyzer step
    for short texts inside set_repetition_guard() / load_engine(), the path tts_say.sh, synth_local.py and rerank.py
    use, so the server relies on it. An older cb_models (e.g. an old Drive copy on Colab) gets the server's own guard
    (install_short_text_guard). Returns which one is active ("cb_models" | "server")."""
    try:
        import cb_models  # noqa: PLC0415

        if hasattr(cb_models, "_short_text_safe"):
            return "cb_models"
    except ImportError:
        pass
    install_short_text_guard()
    return "server"


def _load_normalizer(code_dir: str) -> Callable[[str], str]:
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from az_tts_text import normalize  # noqa: PLC0415

    return normalize


class ChatterboxSynth:
    """The product model: cb_models.load_engine (base S3Gen/voice encoder + fine-tuned T3 + [az] tokenizer) with the
    reference conditionals prepared once. Only ever called from the server's single GPU thread."""

    sr = SR

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engine = None
        self.device = None
        self.cap: int | None = None
        self.cap_hits = 0
        self.hooks_removed = 0
        self.info: dict = {}

    def model_id(self) -> str:
        ckpt = Path(self.cfg.ckpt)
        t3 = next((p for p in (ckpt / "t3_mtl23ls_v2.safetensors", ckpt / "model.safetensors", ckpt) if p.is_file()), None)
        stat = t3.stat() if t3 else None
        step = None
        with contextlib.suppress(OSError, ValueError):
            step = json.loads((ckpt / "export.json").read_text()).get("step")
        ref = Path(self.cfg.ref)
        ref_hash = hashlib.sha1(ref.read_bytes()).hexdigest()[:12] if ref.is_file() else "missing"
        return (f"{ckpt.name}|step={step}|t3={stat.st_size if stat else 0}:{int(stat.st_mtime) if stat else 0}"
                f"|ref={ref_hash}|lang={self.cfg.lang}|dotless_i={int(self.cfg.fix_dotless_i)}")

    def model_text(self, text: str) -> str:
        """chatterbox's punc_norm() upper-cases the first character and the tokenizer lower-cases with str.lower(), so
        "ıldırım" -> "Ildırım" -> "ildırım": a chunk starting with dotless ı (a lone "ı", "ı hərfi") is read with i.
        cb_models.chatterbox_text - the helper every product path uses (load_engine installs it into punc_norm for
        synth_local / tts_say / rerank / the live agent) - prefixes such a text with a space: punc_norm then leaves the
        case alone and its whitespace collapse drops the space, so the tokens are those of "ıldırım.".
        AZCALL_TTS_FIX_DOTLESS_I (default off, see Config) switches it; load() sets the process-wide fix to match. An old
        cb_models without the helper (an old Drive copy) gets the same rule from here."""
        if not self.cfg.fix_dotless_i:
            return text
        try:
            from cb_models import chatterbox_text  # noqa: PLC0415
        except ImportError:
            return " " + text if text[:1] == "ı" else text
        return chatterbox_text(text)

    def load(self) -> dict:
        cfg = self.cfg
        if cfg.code_dir not in sys.path:
            sys.path.insert(0, cfg.code_dir)
        import torch  # noqa: PLC0415
        from cb_models import TOKENIZER_FILE, load_engine, pick_device, resolve_model_dir, tokenizer_json  # noqa: PLC0415

        t0 = time.time()
        self.device = pick_device(cfg.device)
        base = resolve_model_dir(cfg.model_dir or None)
        ckpt = Path(cfg.ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt} (set AZCALL_TTS_CKPT)")
        tok = ckpt / TOKENIZER_FILE
        if not tok.exists():
            tok = tokenizer_json(base, cfg.lang, Path(cfg.cache_dir if cfg.cache_dir not in ("", "off") else "/tmp") / "tokenizer")
        engine = load_engine(base, self.device, ckpt, tok, cfg.lang)
        with contextlib.suppress(ImportError):
            from cb_models import fix_punc_norm_case  # noqa: PLC0415

            fix_punc_norm_case(cfg.fix_dotless_i)  # the server's switch decides, whatever load_engine chose
        engine.prepare_conditionals(cfg.ref, exaggeration=cfg.params.exaggeration)
        self.main_t3, self.alt_t3 = engine.t3, None
        if cfg.alt_ckpt and cfg.alt_voices:
            import copy  # noqa: PLC0415
            from cb_models import load_t3_state  # noqa: PLC0415

            alt = copy.deepcopy(engine.t3)  # before the token-cap wrapper: the copy gets its own
            alt.load_state_dict(load_t3_state(Path(cfg.alt_ckpt)), strict=True)
            self.alt_t3 = alt.eval()
        self.fast_mode = self.install_fast_t3(engine)  # before the caps: they must wrap the fast loop
        if self.alt_t3 is not None:
            self.install_token_cap(engine, self.alt_t3)
        self.install_token_cap(engine)
        # per-request S3Gen flow-matching steps (Params.cfm_steps): engine.generate() never passes n_cfm_timesteps
        s3_inference = engine.s3gen.inference
        self.cfm_steps = 0

        from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE  # noqa: PLC0415

        def s3gen_inference(*args, **kwargs):
            # mtl_tts 0.1.7 only drops SoS/EoS: another special token (e.g. 7945) reaches the flow's embedding lookup,
            # a silent garbage read on MPS/CPU and a device-side assert that poisons the CUDA context (gen_candidates.py
            # filters the same way)
            tok = kwargs.get("speech_tokens")
            if tok is not None:
                kwargs["speech_tokens"] = tok[tok < SPEECH_VOCAB_SIZE]
            if self.cfm_steps and not kwargs.get("n_cfm_timesteps"):
                kwargs["n_cfm_timesteps"] = self.cfm_steps
            return s3_inference(*args, **kwargs)

        engine.s3gen.inference = s3gen_inference
        guard = apply_repetition_guard(cfg.repetition_guard)
        short_guard = short_text_guard()
        self.engine = engine
        self._torch = torch
        self.info = {"device": self.device, "load_s": round(time.time() - t0, 1), "base": str(base),
                     "repetition_guard": guard, "short_text_guard": short_guard, "fix_dotless_i": cfg.fix_dotless_i}
        if self.device == "cuda":
            self.info["gpu"] = torch.cuda.get_device_name(0)
        if self.alt_t3 is not None:
            self.info["alt_ckpt"], self.info["alt_voices"] = cfg.alt_ckpt, sorted(cfg.alt_voices)
        return self.info

    def install_fast_t3(self, engine) -> str:
        """AZCALL_TTS_FAST_T3 = bf16 | fp32 | off (default off): T3 decoding through fast_t3.py (the stock sampling loop
        over a CUDA-graph decoder step; both T3s share one static KV cache). fp32: logits within 6e-5 of stock, x1.3;
        bf16: weights and cache in bfloat16, x2.5 T3 (16.2 -> 6.7 ms per token on the RTX 4070 SUPER, 2026-10-26).
        Runs before install_token_cap, so the cap and hook cleanup wrap the fast loop too. Returns the mode in use."""
        mode = os.environ.get("AZCALL_TTS_FAST_T3", "off").strip().lower()
        if mode not in ("bf16", "fp32") or str(self.device) != "cuda":
            return "off"
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import torch  # noqa: PLC0415
        import fast_t3  # noqa: PLC0415

        t3s = [t for t in (self.main_t3, self.alt_t3) if t is not None]
        if mode == "bf16":
            for t in t3s:
                t.to(torch.bfloat16)
        first = None
        for t in t3s:
            first = fast_t3.install(t, max_len=int(os.environ.get("AZCALL_TTS_FAST_T3_LEN", "1024")), share=first)
        return mode

    def install_token_cap(self, engine, t3=None) -> None:
        """Wraps engine.t3.inference for a long-running server:
        1. engine.generate() hardcodes max_new_tokens=1000 (40 s of speech); cap it at the chunk's longest plausible
           length. Sampling is unchanged token for token, only a runaway attempt ends earlier (and is then retried).
        2. chatterbox 0.1.7 builds a new AlignmentStreamAnalyzer on EVERY inference call, which registers forward hooks
           on T3 attention layers and never removes them (stale hooks keep copying attention maps to the CPU and keep
           every old analyzer alive). cb_models.load_engine now clears them when the next analyzer is built; this
           wrapper also removes the hooks a call added when it returns, so none outlive their call (an old Drive copy
           of cb_models without the fix is covered too)."""
        t3 = t3 if t3 is not None else engine.t3
        original = t3.inference
        tfmr = getattr(t3, "tfmr", None)
        modules = [layer.self_attn for layer in getattr(tfmr, "layers", []) if hasattr(layer, "self_attn")]

        def capped_inference(*args, **kwargs):
            before = [set(getattr(m, "_forward_hooks", {})) for m in modules]
            if self.cap:
                kwargs["max_new_tokens"] = min(kwargs.get("max_new_tokens") or self.cap, self.cap)
            try:
                out = original(*args, **kwargs)
            finally:
                for module, keep in zip(modules, before):
                    for key in [k for k in module._forward_hooks if k not in keep]:
                        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called"):
                            getattr(module, name, {}).pop(key, None)
                        self.hooks_removed += 1
            if self.cap and getattr(out, "shape", None) is not None and out.shape[-1] >= kwargs["max_new_tokens"]:
                self.cap_hits += 1  # a runaway attempt that the cap cut short
            return out

        t3.inference = capped_inference

    def live_hooks(self) -> int | None:
        tfmr = getattr(getattr(self.engine, "t3", None), "tfmr", None)
        if tfmr is None:
            return None
        return sum(len(layer.self_attn._forward_hooks) for layer in tfmr.layers if hasattr(layer, "self_attn"))

    def use_voice(self, voice: str) -> None:
        """Switch the engine's reference conditionals (T3 speaker embedding + prompt tokens, S3Gen prompt) to `voice`,
        prepared once per voice and kept; runs on the single GPU thread like generate()."""
        if voice == getattr(self, "voice", ""):
            return
        conds = getattr(self, "conds_by_voice", None)
        if conds is None:
            conds = self.conds_by_voice = {"": self.engine.conds}
        if voice not in conds:
            # "t3.wav|gen.wav": what is said (T3 speaker embedding + prompt tokens) from one clip, how it sounds (S3Gen
            # prompt) from another - e.g. the owner's product reference for T3 (low slips) + his cleanest recording
            # for S3Gen (DNSMOS 3.2 instead of 2.2); one path = both from the same clip
            spec = self.cfg.voices[voice].split("|")
            self.engine.prepare_conditionals(spec[0], exaggeration=self.cfg.params.exaggeration)
            if len(spec) > 1:
                t3 = self.engine.conds.t3
                self.engine.prepare_conditionals(spec[1], exaggeration=self.cfg.params.exaggeration)
                self.engine.conds = type(self.engine.conds)(t3, self.engine.conds.gen)
            conds[voice] = self.engine.conds
        self.engine.conds = conds[voice]
        alt = getattr(self, "alt_t3", None)
        self.engine.t3 = alt if alt is not None and voice in self.cfg.alt_voices else self.main_t3
        self.voice = voice

    def generate(self, text: str, seed: int, p: Params) -> np.ndarray:
        self.use_voice(getattr(p, "voice", "") or "")
        self._torch.manual_seed(seed)
        self.cfm_steps = getattr(p, "cfm_steps", 0) or 0
        self.cap = token_cap(len(text))
        try:
            wav = self.engine.generate(self.model_text(text), language_id=self.cfg.lang, exaggeration=p.exaggeration,
                                       cfg_weight=p.cfg_weight, temperature=p.temperature,
                                       repetition_penalty=p.repetition_penalty)
        finally:
            self.cap = None
        return wav.squeeze(0).cpu().numpy().astype(np.float32)

    def convert(self, audio16: np.ndarray) -> np.ndarray:
        """Voice conversion (ElevenLabs-style speech-to-speech) with the loaded model's own S3Gen: the source speech is
        tokenised with the S3 speech tokenizer (16 kHz) and re-synthesised with the product voice's reference
        conditionals (engine.conds.gen = the reference clip). The words, timing and intonation come from the source; the
        timbre is the product voice. Long input is cut at the quietest 20 ms frame near every VC_WINDOW_S seconds, each
        piece converted separately and joined with short fades. Returns float32 24 kHz."""
        torch = self._torch
        self.use_voice("")  # speech-to-speech always speaks with the product voice
        gen = self.engine.s3gen
        ref = self.engine.conds.gen
        pieces = split_for_vc(audio16)
        out = []
        with torch.inference_mode():
            for piece in pieces:
                x = torch.from_numpy(piece).float().to(self.device)[None, :]
                tokens, _ = gen.tokenizer(x)
                wav, _ = gen.inference(speech_tokens=tokens, ref_dict=ref)
                out.append(wav.squeeze(0).detach().cpu().numpy().astype(np.float32))
        return join_vc(out)

    def make_scorer(self):
        """training/tts/chatterbox/rerank.Scorer for best-of-N (the tts_say.sh ranking): STT WER on the CPU when a CT2
        model is configured (AZCALL_TTS_STT_MODEL), else duration + prosody only."""
        if self.cfg.code_dir not in sys.path:
            sys.path.insert(0, self.cfg.code_dir)
        from rerank import Scorer  # noqa: PLC0415

        stt = self.cfg.stt_model if self.cfg.stt_model and Path(self.cfg.stt_model).is_dir() else None
        # AZCALL_TTS_STT_DEVICE=cuda (home GPU PC): float16 on the GPU, ~10x faster than int8 on 4 CPU threads
        device = env("AZCALL_TTS_STT_DEVICE", "cpu")
        return Scorer(stt, compute_type="float16" if device == "cuda" else "int8", cpu_threads=4, use_onset=bool(stt),
                      device=device)


class FakeSynth:
    """Model-free backend with the same interface: a 220 Hz tone of the expected length (0.058 s/char). `rtf` adds
    simulated compute time; seeds in `short_seeds` / `long_seeds` return an early-stop / runaway output."""

    sr = SR

    def __init__(self, rtf: float = 0.0, short_seeds: set[int] | None = None, long_seeds: set[int] | None = None,
                 load_s: float = 0.0):
        self.rtf, self.load_s = rtf, load_s
        self.short_seeds, self.long_seeds = short_seeds or set(), long_seeds or set()
        self.device = "fake"
        self.calls: list[tuple[str, int]] = []
        self.info: dict = {}

    def model_id(self) -> str:
        return "fake-tone-v1"

    def load(self) -> dict:
        time.sleep(self.load_s)
        self.info = {"device": "fake", "load_s": self.load_s}
        return self.info

    def generate(self, text: str, seed: int, p: Params) -> np.ndarray:
        self.calls.append((text, seed))
        seconds = EXPECTED_S_PER_CHAR * len(text)
        if seed in self.short_seeds:
            seconds = 0.1
        elif seed in self.long_seeds:
            seconds = max_audio_s(len(text)) + 1.0
        if self.rtf:
            time.sleep(self.rtf * seconds)
        t = np.arange(int(seconds * SR), dtype=np.float32) / SR
        return 0.2 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)


# ------------------------------------------------------------------------------------------------ service
class Busy(Exception):
    pass


class NotReady(Exception):
    pass


class GpuGate:
    """One GPU job at a time. asyncio.Lock wakes waiters in FIFO order, and every CHUNK takes its own slot, so two
    concurrent calls alternate chunk by chunk instead of the second waiting for the whole first reply."""

    def __init__(self, max_waiting: int):
        self.lock = asyncio.Lock()
        self.max_waiting = max_waiting
        self.waiting = 0

    @contextlib.asynccontextmanager
    async def slot(self):
        if self.waiting >= self.max_waiting:
            raise Busy(f"{self.waiting} chunks already queued")
        self.waiting += 1
        try:
            await self.lock.acquire()
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self.lock.release()

    def idle(self) -> bool:
        return self.waiting == 0 and not self.lock.locked()


@dataclass
class Request:
    text: str
    params: Params
    id: str = ""
    normalize: bool = True
    cache: bool = True
    pause_sentence_ms: int = 300
    pause_clause_ms: int = 150
    lead_ms: float = 180.0
    max_words: int = 14
    keep_clause_comma: bool = False
    best_of: int = 1
    verify: bool = False


def _num(data: dict, name: str, default: float, lo: float, hi: float) -> float:
    value = data.get(name, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a number in [{lo}, {hi}]")
    return value


def _int(data: dict, name: str, default: int, lo: int, hi: int) -> int:
    value = _num(data, name, default, lo, hi)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _bool(data: dict, name: str, default: bool) -> bool:
    value = data.get(name, default)
    if value is None:
        return default
    if not isinstance(value, bool):  # "false" (a string) would be truthy
        raise ValueError(f"{name} must be true or false")
    return value


def parse_request(data: dict, cfg: Config) -> Request:
    if not isinstance(data, dict):
        raise ValueError("request must be a JSON object")
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text is required")
    if len(text) > cfg.max_chars:
        raise ValueError(f"text longer than {cfg.max_chars} characters; split it")
    d = cfg.params
    params = Params(exaggeration=float(_num(data, "exaggeration", d.exaggeration, 0.0, 2.0)),
                    cfg_weight=float(_num(data, "cfg_weight", d.cfg_weight, 0.0, 1.0)),
                    temperature=float(_num(data, "temperature", d.temperature, 0.05, 1.5)),
                    repetition_penalty=d.repetition_penalty,
                    seed=_int(data, "seed", d.seed, 0, 2**31 - 1),
                    cfm_steps=_int(data, "cfm_steps", d.cfm_steps, 0, 10),
                    voice=str(data.get("voice") or ""))
    if params.voice and params.voice not in cfg.voices:
        raise ValueError(f"unknown voice {params.voice!r}; available: {sorted(cfg.voices)}")
    return Request(text=text, params=params, id=str(data.get("id", ""))[:64],
                   normalize=_bool(data, "normalize", True), cache=_bool(data, "cache", True),
                   pause_sentence_ms=_int(data, "pause_sentence_ms", 300, 0, 3000),
                   pause_clause_ms=_int(data, "pause_clause_ms", 150, 0, 3000),
                   lead_ms=float(_num(data, "lead_ms", cfg.lead_ms, 0, 3000)),
                   max_words=_int(data, "max_words", cfg.max_words, 3, 40),
                   keep_clause_comma=_bool(data, "keep_clause_comma", False),
                   best_of=_int(data, "best_of", cfg.best_of, 1, MAX_BEST_OF),
                   verify=_bool(data, "verify", cfg.verify))


class TTSService:
    def __init__(self, synth, cfg: Config, cache: AudioCache | None = None, normalizer: Callable[[str], str] | None = None,
                 scorer=None):
        self.synth, self.cfg = synth, cfg
        if cache is None:
            disk = None if cfg.cache_dir in ("", "off", "none") else cfg.cache_dir
            cache = AudioCache(int(cfg.cache_mb * 2**20), disk, int(cfg.disk_cache_mb * 2**20))
        self.cache = cache
        self.normalizer = normalizer
        self.scorer, self._scorer_tried = scorer, scorer is not None  # best-of-N ranking (rerank.Scorer), lazy
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-gpu")
        self.cpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-score")
        self.gate: GpuGate | None = None
        self.state, self.error = "starting", ""
        self.model_id = synth.model_id()
        self.started = time.time()
        self.warmup: dict = {}
        self.recent: deque[dict] = deque(maxlen=50)  # GPU chunk timings (best-of-1 chunks: the live path)
        self.counters = {"requests": 0, "chunks": 0, "gpu_chunks": 0, "retried_chunks": 0, "failed_chunks": 0,
                         "take_errors": 0, "busy": 0, "cancelled": 0, "prewarmed": 0}
        self.prewarm_status = {"phrases": 0, "chunks": 0, "done": 0, "running": False}
        self._background: list[asyncio.Task] = []
        self._scorer_lock: asyncio.Lock | None = None

    # ---- lifecycle
    async def start(self) -> None:
        self.gate = GpuGate(self.cfg.max_queue)
        self._scorer_lock = asyncio.Lock()
        if self.normalizer is None:
            self.normalizer = _load_normalizer(self.cfg.code_dir)
        self.prewarm_status["running"] = bool(self.cfg.prewarm)  # set before ready, so waiters see it at once
        self._background.append(asyncio.create_task(self._load_and_warm()))

    async def stop(self) -> None:
        for task in self._background:
            task.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.cpu_executor.shutdown(wait=False, cancel_futures=True)

    async def _load_and_warm(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            self.state = "loading"
            info = await loop.run_in_executor(self.executor, self.synth.load)
            log.info("model loaded: %s", info)
            self.state = "warming"
            t0 = time.time()
            text = self.normalizer(self.cfg.warmup_text)
            pcm, meta = await loop.run_in_executor(self.executor, self._synth_sync, text, self.cfg.params, self.cfg.retries)
            if meta["verdict"] == "ok":  # the warm-up phrase is the standard greeting: keep it
                self.cache.put(self.cache_key(text, self.cfg.params), pcm)
            self.warmup = {"text": text, "wall_s": round(time.time() - t0, 2), "audio_s": round(pcm_seconds(pcm), 2), **meta}
            self.state = "ready"
            log.info("ready (warm-up %s)", self.warmup)
        except Exception as exc:  # noqa: BLE001 - surfaced through /health
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            self.prewarm_status["running"] = False
            log.exception("model load failed")
            return
        if self.cfg.prewarm:
            await self._prewarm(Path(self.cfg.prewarm))

    async def _idle(self) -> None:
        while not self.gate.idle():
            await asyncio.sleep(0.2)

    async def _prewarm(self, path: Path) -> None:
        """Synthesise fixed phrases into the cache (best of AZCALL_TTS_PREWARM_BEST_OF) in idle GPU time: every take
        waits until no request is queued or running, so a live request that arrives meanwhile waits for at most one
        prewarm take. /health "prewarm" shows the progress (bench.py waits for it, so it measures a quiet GPU)."""
        status = self.prewarm_status
        try:
            phrases = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
            texts = []
            for phrase in phrases:
                req = parse_request({"text": phrase}, self.cfg)
                texts += [c.text for c in plan_chunks(self.normalizer(phrase), req.max_words, pause_clause_ms=req.pause_clause_ms)]
            status.update(phrases=len(phrases), chunks=len(texts), done=0, running=True)
            for text in texts:
                try:
                    _, meta = await self.chunk_pcm(text, self.cfg.params, best_of=self.cfg.prewarm_best_of, background=True)
                    self.counters["prewarmed"] += not meta["cached"]
                except Exception as exc:  # noqa: BLE001 - Busy, a model error: prewarm is best effort
                    log.warning("prewarm of %r failed: %s: %s", text[:60], type(exc).__name__, exc)
                status["done"] += 1
            log.info("prewarm done: %d new chunks", self.counters["prewarmed"])
        except (OSError, ValueError) as exc:
            log.warning("prewarm file unusable: %s", exc)
        finally:
            status["running"] = False

    # ---- voice conversion (speech-to-speech)
    async def convert(self, audio16: np.ndarray) -> tuple[bytes, dict]:
        """Source speech (float32 16 kHz mono) -> the same speech in the product voice, 24 kHz pcm_s16le."""
        if self.state != "ready":
            raise NotReady(self.state)
        convert = getattr(self.synth, "convert", None)
        if convert is None:
            raise ValueError("this backend has no voice conversion")
        seconds = len(audio16) / VC_SR_IN
        if seconds > VC_MAX_S:
            raise ValueError(f"audio is longer than {VC_MAX_S:.0f} s")
        if seconds < 0.3:
            raise ValueError("audio is too short")
        loop = asyncio.get_running_loop()
        t0 = time.time()
        async with self.gate.slot():
            wav = await loop.run_in_executor(self.executor, convert, audio16.astype(np.float32))
        pcm = to_pcm16(self._resample(wav))
        self.counters["vc"] = self.counters.get("vc", 0) + 1
        return pcm, {"source_s": round(seconds, 2), "audio_s": round(pcm_seconds(pcm), 2), "wall_s": round(time.time() - t0, 2)}

    # ---- synthesis
    def _resample(self, wav: np.ndarray) -> np.ndarray:
        if self.synth.sr == SR:  # Chatterbox is 24 kHz already; keep the contract for any other backend
            return wav
        n = int(len(wav) * SR / self.synth.sr)
        return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)

    def _synth_sync(self, text: str, params: Params, retries: int) -> tuple[bytes, dict]:
        t0 = time.time()
        wav, meta = synth_with_retry(lambda t, s: self.synth.generate(t, s, params), text, params.seed, retries,
                                     self.synth.sr)
        meta["synth_s"] = round(time.time() - t0, 3)
        return to_pcm16(self._resample(wav)), meta

    def cache_key(self, text: str, params: Params, best_of: int = 1, verified: bool = False) -> str:
        """Checkpoint + reference + front-end switches (model_id), repetition guard, retries, sampling parameters and
        seed, the chunk text and the quality tier (best_of)."""
        p = asdict(params)
        voice = p.pop("voice", "")
        if voice:  # the default voice keeps the keys it had before voices existed (warm caches stay valid)
            p["voice"] = voice + ":" + self.voice_hash(voice)
            if self.cfg.alt_ckpt and voice in self.cfg.alt_voices:  # spoken by the second T3: its own cache entries
                p["voice"] += "@" + Path(self.cfg.alt_ckpt).name + ":" + str(int(Path(self.cfg.alt_ckpt).stat().st_mtime))
        if verified:  # a content-checked take: unverified cache entries never answer a verify request
            p["verified"] = 1
        return AudioCache.key(model=self.model_id, text=text, retries=self.cfg.retries, guard=self.cfg.repetition_guard,
                              best_of=best_of, **p)

    def voice_hash(self, voice: str) -> str:
        paths = [Path(p) for p in self.cfg.voices.get(voice, "").split("|")]
        if not all(p.is_file() for p in paths):
            return "missing"
        memo = self.__dict__.setdefault("_voice_hashes", {})
        key = tuple((str(p), p.stat().st_mtime) for p in paths)
        if key not in memo:
            memo[key] = hashlib.sha1(b"".join(p.read_bytes() for p in paths)).hexdigest()[:12]
        return memo[key]

    def cache_keys(self, text: str, params: Params, best_of: int = 1, verified: bool = False) -> list[str]:
        """Lookup order for a request of quality best_of: the best tier first, down to best_of. A prewarmed best-of-3
        take serves live best-of-1 requests; a best-of-1 take never answers a best-of-3 request."""
        return [self.cache_key(text, params, tier, verified) for tier in range(MAX_BEST_OF, max(1, best_of) - 1, -1)]

    async def chunk_pcm(self, text: str, params: Params, use_cache: bool = True, best_of: int = 1,
                        background: bool = False, verify: bool = False) -> tuple[bytes, dict]:
        if use_cache:
            _, pcm = self.cache.get_first(self.cache_keys(text, params, best_of, verify))
            if pcm is not None:
                return pcm, {"cached": True, "attempts": 0, "verdict": "ok", "synth_s": 0.0}
        if self.state != "ready":
            raise NotReady(self.state)
        if best_of > 1:
            pcm, meta = await self._best_of(text, params, best_of, background)
        else:
            if background:
                await self._idle()
            loop = asyncio.get_running_loop()
            async with self.gate.slot():
                pcm, meta = await loop.run_in_executor(self.executor, self._synth_sync, text, params, self.cfg.retries)
            self.recent.append({"synth_s": meta["synth_s"], "audio_s": pcm_seconds(pcm), "attempts": meta["attempts"]})
        if verify:
            pcm, meta = await self._verify(text, params, pcm, meta)
        self.counters["gpu_chunks"] += 1
        self.counters["retried_chunks"] += meta["attempts"] > 1
        self.counters["failed_chunks"] += meta["verdict"] != "ok"
        self.counters["take_errors"] += len(meta.get("errors", ()))
        ok = meta["verdict"] == "ok" and (not verify or meta.get("verify_ok", False))
        if ok:  # never cache a failed (early-stopped / incomplete) chunk: the next request retries it
            self.cache.put(self.cache_key(text, params, meta.get("best_of", 1), verify), pcm)
        return pcm, {"cached": False, **meta}

    def _chunk_wer(self, scorer, pcm: bytes, text: str) -> float:
        """WER of the STT read-back of one chunk against its text (rerank.words normalisation: numbers spoken)."""
        from rerank import words  # noqa: PLC0415

        wav = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(wav) < SR * 0.2:
            return 1.0
        hyp, _ = scorer.transcribe(wav, SR)
        ref, got = words(text).split(), words(hyp).split()
        return word_error_rate(ref, got)

    async def _verify(self, text: str, params: Params, pcm: bytes, meta: dict) -> tuple[bytes, dict]:
        """Content check of a finished chunk (Config.verify): more takes with new seeds while the read-back WER is above
        verify_max_wer; the take with the lowest WER is returned. Without an STT scorer the chunk passes unchecked."""
        scorer = await self._get_scorer()
        if scorer is None or getattr(scorer, "stt", None) is None:
            return pcm, {**meta, "verify_ok": True, "verify_wer": None}
        loop = asyncio.get_running_loop()
        wer = await loop.run_in_executor(self.cpu_executor, self._chunk_wer, scorer, pcm, text)
        best, best_wer, best_meta, takes = pcm, wer, meta, 1
        self.counters["verified_chunks"] = self.counters.get("verified_chunks", 0) + 1
        for k in range(1, self.cfg.verify_retries + 1):
            if best_wer <= self.cfg.verify_max_wer:
                break
            log.warning("verify: chunk WER %.2f > %.2f, new take %d: %r", best_wer, self.cfg.verify_max_wer, k, text[:60])
            self.counters["verify_retakes"] = self.counters.get("verify_retakes", 0) + 1
            p2 = replace(params, seed=params.seed + 101 * k)
            async with self.gate.slot():
                pcm2, meta2 = await loop.run_in_executor(self.executor, self._synth_sync, text, p2, self.cfg.retries)
            takes += 1
            wer2 = await loop.run_in_executor(self.cpu_executor, self._chunk_wer, scorer, pcm2, text)
            if meta2["verdict"] == "ok" and wer2 < best_wer:
                best, best_wer, best_meta = pcm2, wer2, meta2
        ok = best_wer <= self.cfg.verify_max_wer
        if not ok:
            self.counters["verify_failed"] = self.counters.get("verify_failed", 0) + 1
        return best, {**best_meta, "verify_ok": ok, "verify_wer": round(best_wer, 3), "verify_takes": takes}

    async def _get_scorer(self):
        async with self._scorer_lock:
            if not self._scorer_tried:
                self._scorer_tried = True
                make = getattr(self.synth, "make_scorer", None)
                if make is not None:
                    try:  # loads the STT model: seconds, on the CPU thread
                        self.scorer = await asyncio.get_running_loop().run_in_executor(self.cpu_executor, make)
                    except Exception as exc:  # noqa: BLE001 - no rerank.py (old Drive copy), bad STT dir, ...
                        log.warning("best_of: no scorer (%s: %s); the first complete take is used", type(exc).__name__, exc)
        return self.scorer

    async def _best_of(self, text: str, params: Params, best_of: int, background: bool) -> tuple[bytes, dict]:
        """Best of N complete takes (seeds seed, seed+1, ...; at most best_of + retries takes), each take in its own
        GPU slot so a live chunk can run between two takes. Complete takes are scored on the CPU with rerank.Scorer
        (STT WER + duration + prosody/onset, the tts_say.sh ranking) while the GPU makes the next take. Without a
        scorer the first complete take is used (tier 1); when no take is complete, the one closest to the expected
        length is returned (verdict short/long, not cached)."""
        loop = asyncio.get_running_loop()
        t0 = time.time()
        scorer = await self._get_scorer()
        want = best_of if scorer is not None else 1
        takes, durations, errors, pending, last_exc = [], [], [], {}, None
        for attempt in range(want + max(0, self.cfg.retries)):
            if background:
                await self._idle()
            seed = params.seed + attempt
            try:
                async with self.gate.slot():
                    wav = await loop.run_in_executor(self.executor, self.synth.generate, text, seed, params)
            except Busy:
                raise
            except Exception as exc:  # noqa: BLE001 - a failing take is retried with the next seed
                log.warning("take failed (seed %d, %r): %s: %s", seed, text[:60], type(exc).__name__, exc)
                errors.append(f"{type(exc).__name__}: {exc}"[:200])
                durations.append(None)
                last_exc = exc
                continue
            wav = self._resample(wav)
            duration = len(wav) / SR
            durations.append(round(duration, 2))
            takes.append((wav, seed, judge(duration, len(text))))
            if takes[-1][2] == "ok" and scorer is not None:
                pending[len(takes) - 1] = loop.run_in_executor(self.cpu_executor, scorer.score, wav, SR, text)
            if sum(verdict == "ok" for _, _, verdict in takes) >= want:
                break
        if not takes:
            raise last_exc
        rows = {}
        for index, future in pending.items():
            try:
                rows[index] = await future
            except Exception as exc:  # noqa: BLE001 - e.g. prosody_stats missing: rank what could be scored
                log.warning("scoring failed: %s: %s", type(exc).__name__, exc)
        complete = [i for i, (_, _, verdict) in enumerate(takes) if verdict == "ok"]
        if rows:
            chosen = min(rows, key=lambda i: (rows[i].get("score", float("inf")), i))
        elif complete:
            chosen = complete[0]
        else:
            chosen = min(range(len(takes)), key=lambda i: length_error(len(takes[i][0]) / SR, len(text)))
        wav, seed, verdict = takes[chosen]
        row = rows.get(chosen, {})
        meta = {"attempts": len(durations), "verdict": verdict, "durations": durations, "seed": seed,
                "best_of": max(1, len(rows)), "score": row.get("score"), "wer": row.get("wer"),
                "synth_s": round(time.time() - t0, 3)}
        if errors:
            meta["errors"] = errors
        return to_pcm16(wav), meta

    async def stream(self, req: Request, cancelled: Callable[[], bool] = lambda: False) -> AsyncIterator[dict]:
        """Yields {"type": "start"}, then per chunk {"type": "chunk", ..., "pcm": bytes}, then {"type": "done"}."""
        if self.state != "ready":
            raise NotReady(self.state if self.state != "error" else f"error: {self.error}")
        t0 = time.time()
        text = self.normalizer(req.text) if req.normalize else " ".join(req.text.split())
        longest = max(text.split(), key=len, default="")
        if len(longest) > self.cfg.max_word_chars:
            raise ValueError(f"a {len(longest)}-character word cannot be spoken (limit {self.cfg.max_word_chars}): "
                             "spell it out or split it")
        chunks = plan_chunks(text, req.max_words, pause_sentence_ms=req.pause_sentence_ms,
                             pause_clause_ms=req.pause_clause_ms, keep_clause_comma=req.keep_clause_comma)
        if not chunks:
            raise ValueError("nothing to say: no letters or digits after normalisation")
        self.counters["requests"] += 1
        yield {"type": "start", "id": req.id, "sample_rate": SR, "format": "pcm_s16le", "normalized": text,
               "chunks": [c.text for c in chunks]}
        audio_s = synth_s = 0.0
        ttfc = None
        for index, chunk in enumerate(chunks):
            if cancelled():
                self.counters["cancelled"] += 1
                yield {"type": "done", "id": req.id, "cancelled": True, "audio_s": round(audio_s, 3),
                       "synth_s": round(synth_s, 3), "ttfc_s": ttfc, "wall_s": round(time.time() - t0, 3)}
                return
            pcm, meta = await self.chunk_pcm(chunk.text, req.params, use_cache=req.cache, best_of=req.best_of,
                                             verify=req.verify)
            self.counters["chunks"] += 1
            if index == 0 and req.lead_ms:
                pcm = silence(req.lead_ms) + pcm
            if chunk.gap_ms:
                pcm += silence(chunk.gap_ms)
            audio_s += pcm_seconds(pcm)
            synth_s += meta["synth_s"]
            if ttfc is None:
                ttfc = round(time.time() - t0, 3)
            yield {"type": "chunk", "id": req.id, "index": index, "text": chunk.text, "samples": len(pcm) // 2,
                   "audio_s": round(pcm_seconds(pcm), 3), "pcm": pcm, **meta}
        wall = time.time() - t0
        yield {"type": "done", "id": req.id, "cancelled": False, "audio_s": round(audio_s, 3),
               "synth_s": round(synth_s, 3), "ttfc_s": ttfc, "wall_s": round(wall, 3),
               "rtf": round(wall / max(audio_s, 1e-3), 3)}

    def health(self) -> dict:
        recent = list(self.recent)
        rtf = [r["synth_s"] / max(r["audio_s"], 1e-3) for r in recent]
        return {"status": self.state, "error": self.error or None, "model": self.model_id,
                "device": getattr(self.synth, "device", None), **{k: v for k, v in self.synth.info.items() if k != "device"},
                "ckpt": self.cfg.ckpt, "ref": self.cfg.ref, "voices": sorted(self.cfg.voices), "lang": self.cfg.lang, "sample_rate": SR,
                "format": "pcm_s16le", "params": asdict(self.cfg.params), "retries": self.cfg.retries,
                "repetition_guard": self.cfg.repetition_guard, "max_words": self.cfg.max_words,
                "max_word_chars": self.cfg.max_word_chars, "best_of": self.cfg.best_of, "lead_ms": self.cfg.lead_ms,
                "auth": bool(self.cfg.token),
                "queue": {"waiting": self.gate.waiting if self.gate else 0,
                          "busy": bool(self.gate and self.gate.lock.locked()), "max": self.cfg.max_queue},
                "cache": self.cache.stats(), "counters": dict(self.counters), "warmup": self.warmup,
                "prewarm": dict(self.prewarm_status),
                "recent_rtf_median": round(float(np.median(rtf)), 3) if rtf else None,
                "cap_hits": getattr(self.synth, "cap_hits", None),
                "t3_hooks_removed": getattr(self.synth, "hooks_removed", None),
                "fast_t3": getattr(self.synth, "fast_mode", None),
                "t3_live_hooks": self.synth.live_hooks() if hasattr(self.synth, "live_hooks") else None,
                "uptime_s": round(time.time() - self.started, 1)}


# ------------------------------------------------------------------------------------------------ HTTP / WebSocket
def create_app(service: TTSService):
    from fastapi import FastAPI, Request as HTTPRequest, WebSocket, WebSocketDisconnect  # noqa: PLC0415
    from fastapi.responses import JSONResponse, Response, StreamingResponse  # noqa: PLC0415

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        await service.start()
        yield
        await service.stop()

    app = FastAPI(title="AzCall TTS", lifespan=lifespan)
    app.state.service = service

    def authorized(headers) -> bool:
        if not service.cfg.token:
            return True
        given = headers.get("authorization", "")
        return hmac.compare_digest(given.encode(), f"Bearer {service.cfg.token}".encode())

    def error(code: int, message: str, **extra) -> JSONResponse:
        headers = {"Retry-After": "1"} if code == 503 else None
        return JSONResponse({"error": message, **extra}, status_code=code, headers=headers)

    async def read_request(http: HTTPRequest) -> Request:
        try:
            data = await http.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("body must be JSON") from exc
        return parse_request(data, service.cfg)

    @app.get("/")
    async def index():
        return {"service": "azcall-tts", "endpoints": ["GET /health", "POST /tts", "POST /tts/stream", "POST /vc", "WS /ws"],
                "sample_rate": SR, "format": "pcm_s16le mono"}

    @app.get("/health")
    async def health(http: HTTPRequest):
        body = service.health()
        if not authorized(http.headers):  # public tunnel: no paths / counters for anonymous callers
            body = {"status": body["status"], "sample_rate": SR, "auth": True}
        return JSONResponse(body, status_code=200 if body["status"] == "ready" else 503)

    @app.post("/tts")
    async def tts(http: HTTPRequest):
        if not authorized(http.headers):
            return error(401, "unauthorized")
        try:
            req = await read_request(http)
            parts, done = [], {}
            async for event in service.stream(req):
                if event["type"] == "chunk":
                    parts.append(event["pcm"])
                elif event["type"] == "done":
                    done = event
        except ValueError as exc:
            return error(400 if "longer than" not in str(exc) else 413, str(exc))
        except NotReady as exc:
            return error(503, f"model not ready ({exc})")
        except Busy as exc:
            service.counters["busy"] += 1
            return error(503, f"busy: {exc}")
        except Exception as exc:  # noqa: BLE001 - every take of a chunk raised (CUDA OOM, ...): JSON, not a bare 500
            log.exception("synthesis failed")
            return error(500, f"{type(exc).__name__}: {exc}")
        headers = {"X-TTS-Audio-S": str(done.get("audio_s")), "X-TTS-Synth-S": str(done.get("synth_s")),
                   "X-TTS-Wall-S": str(done.get("wall_s")), "X-TTS-Sample-Rate": str(SR)}
        return Response(wav_bytes(b"".join(parts)), media_type="audio/wav", headers=headers)

    @app.post("/vc")
    async def vc(http: HTTPRequest):
        """Speech-to-speech: body = WAV (any rate, mono or stereo; mixed to mono, resampled to 16 kHz) -> WAV 24 kHz in the
        product voice. Up to AZCALL_TTS_VC_MAX_S (120 s)."""
        if not authorized(http.headers):
            return error(401, "unauthorized")
        body = await http.body()
        try:
            with wave.open(io.BytesIO(body)) as w:
                sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
                raw = w.readframes(w.getnframes())
            if width != 2:
                raise ValueError("WAV must be 16-bit PCM")
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            if sr != VC_SR_IN:
                n = int(len(x) * VC_SR_IN / sr)
                x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
            pcm, meta = await service.convert(x)
        except (wave.Error, EOFError) as exc:
            return error(400, f"body must be a 16-bit PCM WAV ({exc})")
        except ValueError as exc:
            return error(400, str(exc))
        except NotReady as exc:
            return error(503, f"model not ready ({exc})")
        except Busy as exc:
            service.counters["busy"] += 1
            return error(503, f"busy: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("voice conversion failed")
            return error(500, f"{type(exc).__name__}: {exc}")
        headers = {"X-VC-Source-S": str(meta["source_s"]), "X-VC-Audio-S": str(meta["audio_s"]), "X-VC-Wall-S": str(meta["wall_s"])}
        return Response(wav_bytes(pcm), media_type="audio/wav", headers=headers)

    @app.post("/tts/stream")
    async def tts_stream(http: HTTPRequest):
        if not authorized(http.headers):
            return error(401, "unauthorized")
        try:
            req = await read_request(http)
            events = service.stream(req)
            start = await anext(events)  # validation / not-ready / busy before the first byte -> proper HTTP errors
            first = await anext(events)
        except ValueError as exc:
            return error(400 if "longer than" not in str(exc) else 413, str(exc))
        except NotReady as exc:
            return error(503, f"model not ready ({exc})")
        except Busy as exc:
            service.counters["busy"] += 1
            return error(503, f"busy: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("synthesis failed")
            return error(500, f"{type(exc).__name__}: {exc}")

        async def body():  # after the first byte the status is sent: an error can only end the stream early
            yield first["pcm"]
            try:
                async for event in events:
                    if event["type"] == "chunk":
                        yield event["pcm"]
            except Busy:
                service.counters["busy"] += 1
                log.warning("stream aborted: busy")
            except Exception:  # noqa: BLE001
                log.exception("stream aborted: synthesis failed")

        return StreamingResponse(body(), media_type=f"audio/L16;rate={SR};channels=1",
                                 headers={"X-TTS-Sample-Rate": str(SR), "X-TTS-Chunks": str(len(start["chunks"])),
                                          "Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        if not authorized(socket.headers):
            await socket.close(code=4401)
            return
        await socket.accept()
        inbox: asyncio.Queue = asyncio.Queue()
        cancel = {"id": None, "all": False}

        async def reader():
            try:
                while True:
                    message = await socket.receive()
                    if message["type"] == "websocket.disconnect":
                        break
                    raw = message.get("text")
                    if raw is None:
                        continue  # binary frames from the client are ignored
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        data = {"type": "invalid"}
                    if isinstance(data, dict) and data.get("type") == "cancel":
                        if data.get("id"):
                            cancel["id"] = str(data["id"])
                        else:
                            cancel["all"] = True
                        continue
                    inbox.put_nowait(data)
            except (WebSocketDisconnect, RuntimeError):
                pass
            finally:
                inbox.put_nowait(None)

        reader_task = asyncio.create_task(reader())
        try:
            while True:
                data = await inbox.get()
                if data is None:
                    break
                cancel["all"], cancel["id"] = False, None
                rid = str(data.get("id", "")) if isinstance(data, dict) else ""
                try:
                    if isinstance(data, dict) and data.get("type") == "ping":
                        await socket.send_json({"type": "pong", "status": service.state})
                        continue
                    req = parse_request(data, service.cfg)
                    gone = lambda: reader_task.done() or cancel["all"] or (cancel["id"] is not None and cancel["id"] == req.id)  # noqa: E731
                    async for event in service.stream(req, cancelled=gone):
                        pcm = event.pop("pcm", None)
                        await socket.send_json(event)
                        if pcm is not None:
                            await socket.send_bytes(pcm)
                except ValueError as exc:
                    await socket.send_json({"type": "error", "id": rid, "code": 400, "message": str(exc)})
                except NotReady as exc:
                    await socket.send_json({"type": "error", "id": rid, "code": 503, "message": f"model not ready ({exc})"})
                except Busy as exc:
                    service.counters["busy"] += 1
                    await socket.send_json({"type": "error", "id": rid, "code": 503, "message": f"busy: {exc}"})
                except Exception as exc:  # noqa: BLE001 - a model failure (CUDA OOM, ...) or a dead socket
                    if reader_task.done():
                        break
                    log.exception("synthesis failed")
                    await socket.send_json({"type": "error", "id": rid, "code": 500,
                                            "message": f"{type(exc).__name__}: {exc}"})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            reader_task.cancel()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=env("AZCALL_TTS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(envf("AZCALL_TTS_PORT", 8000)))
    parser.add_argument("--device", help="override AZCALL_TTS_DEVICE (auto | cuda | mps | cpu)")
    parser.add_argument("--fake", action="store_true", help="model-free tone backend (protocol tests)")
    parser.add_argument("--fake-rtf", type=float, default=0.0)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--exit-with-parent", action="store_true",
                        help="stop when the launching process dies (bench.py --spawn), so no orphan holds the GPU")
    args = parser.parse_args()
    if args.exit_with_parent:
        parent = os.getppid()

        def watch_parent():
            while os.getppid() == parent:
                time.sleep(2)
            os._exit(0)

        threading.Thread(target=watch_parent, daemon=True, name="parent-watch").start()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("chatterbox").setLevel(logging.WARNING)  # "EOS token detected" on every chunk otherwise
    cfg = Config()
    if args.device:
        cfg.device = args.device
    if args.host not in ("127.0.0.1", "localhost", "::1") and not cfg.token:
        log.warning("listening on %s without AZCALL_TTS_TOKEN: anyone who reaches the port can use the GPU", args.host)
    synth = FakeSynth(rtf=args.fake_rtf) if args.fake else ChatterboxSynth(cfg)
    service = TTSService(synth, cfg)
    import uvicorn  # noqa: PLC0415
    from uvicorn.config import WS_PROTOCOLS  # noqa: PLC0415

    ws_impl = "websockets-sansio" if "websockets-sansio" in WS_PROTOCOLS else "auto"
    uvicorn.run(create_app(service), host=args.host, port=args.port, log_level=args.log_level, ws=ws_impl,
                ws_per_message_deflate=False, ws_max_size=1 << 20)


if __name__ == "__main__":
    main()
