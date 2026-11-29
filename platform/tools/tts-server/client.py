#!/usr/bin/env python3
"""Client for tools/tts-server/server.py: stream 24 kHz 16-bit mono PCM of Azerbaijani text from the AzCall TTS server.

    from client import synthesize_stream, TTSClient
    for pcm in synthesize_stream("ws://127.0.0.1:8000/ws", "Salam, sizə necə kömək edə bilərəm?"):
        play(pcm)                      # bytes, pcm_s16le mono 24 kHz, one model chunk (+ its trailing pause) each

    tts = TTSClient("wss://<tunnel>/ws", token=os.environ.get("AZCALL_TTS_TOKEN"))   # one socket, many sentences
    for pcm in tts.stream("Bəli, başa düşdüm."): ...
    tts.cancel()                       # barge-in: the server stops after the chunk it is synthesising

URL forms: ws:// or wss:// -> WebSocket (/ws is appended when the path is empty); http:// or https:// -> POST /tts/stream
(stdlib only, works through any HTTP proxy/tunnel). WebSocket needs the `websockets` package (>= 13, sync client).
CLI: client.py --url ws://127.0.0.1:8000/ws "Salam, necəsiniz?" -o out.wav [--token T] [--seed 0] [--no-cache]
     [--best-of N] [--play]
     prints time-to-first-chunk, audio length, wall time and RTF as JSON.
"""
from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from typing import Iterator

SR = 24000


class TTSError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(f"tts server {code}: {message}")
        self.code = code


def _ws_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(path=parts.path if parts.path not in ("", "/") else "/ws"))


def _headers(token: str | None) -> dict:
    return {"Authorization": f"Bearer {token}"} if token else {}


class TTSClient:
    """A persistent WebSocket session (reconnects once per request on a dropped connection). Not thread-safe: use
    one instance per call/thread. `events` collects the server's JSON events of the last request (start/chunk/done)."""

    def __init__(self, url: str, token: str | None = None, timeout: float = 60.0):
        self.url, self.token, self.timeout = _ws_url(url), token if token is not None else os.environ.get("AZCALL_TTS_TOKEN"), timeout
        self.conn = None
        self.events: list[dict] = []
        self._lock = threading.Lock()
        self._current_id = ""
        self._counter = 0

    def connect(self):
        from websockets.sync.client import connect  # noqa: PLC0415

        if self.conn is None:
            # entered as a context manager (websockets >= 17.1 deprecates bare connect(); older versions accept both)
            stack = contextlib.ExitStack()
            self.conn = stack.enter_context(connect(
                self.url, additional_headers=_headers(self.token), max_size=None, compression=None,
                open_timeout=min(self.timeout, 15), ping_interval=20, ping_timeout=self.timeout))
            self._stack = stack
        return self.conn

    def close(self) -> None:
        if self.conn is not None:
            try:
                self._stack.close()
            except Exception:  # noqa: BLE001 - already closed by the peer
                pass
            finally:
                self.conn = None

    def cancel(self) -> None:
        """Ask the server to stop the current request after its in-flight chunk (safe to call from another thread)."""
        if self.conn is not None and self._current_id:
            try:
                self.conn.send(json.dumps({"type": "cancel", "id": self._current_id}))
            except Exception:  # noqa: BLE001 - connection already gone
                pass

    def stream(self, text: str, **options) -> Iterator[bytes]:
        self._counter += 1
        rid = str(options.pop("id", f"r{self._counter}-{int(time.time() * 1000) % 10**8}"))
        request = json.dumps({"text": text, "id": rid, **options}, ensure_ascii=False)
        for attempt in (0, 1):
            try:
                conn = self.connect()
                conn.send(request)
                break
            except Exception:  # noqa: BLE001 - stale socket: reconnect once
                self.close()
                if attempt:
                    raise
        self._current_id, self.events = rid, []
        pending_chunk = False
        try:
            while True:
                message = conn.recv(timeout=self.timeout)
                if isinstance(message, bytes):
                    if pending_chunk:
                        pending_chunk = False
                        yield message
                    continue
                event = json.loads(message)
                if event.get("id", rid) != rid and event.get("type") != "pong":
                    continue  # leftovers of an earlier, cancelled request on this socket
                self.events.append(event)
                kind = event.get("type")
                if kind == "chunk":
                    pending_chunk = True
                elif kind == "done":
                    return
                elif kind == "error":
                    raise TTSError(int(event.get("code", 500)), event.get("message", ""))
        except GeneratorExit:
            # caller stopped iterating (barge-in): the server stops after its in-flight chunk; frames still on the
            # wire carry this request's id and are skipped by the next stream() on this socket
            self.cancel()
            raise
        except TimeoutError:
            self.close()
            raise
        finally:
            self._current_id = ""

    def synthesize(self, text: str, **options) -> bytes:
        return b"".join(self.stream(text, **options))


def _http_stream(url: str, text: str, token: str | None, timeout: float, **options) -> Iterator[bytes]:
    parts = urllib.parse.urlsplit(url)
    path = parts.path.rstrip("/")
    path = path if path.endswith("/tts/stream") else path + "/tts/stream"
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.netloc, timeout=timeout)
    try:
        body = json.dumps({"text": text, **options}, ensure_ascii=False).encode()
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", **_headers(token)})
        resp = conn.getresponse()
        if resp.status != 200:
            data = resp.read()
            try:
                message = json.loads(data).get("error", "")
            except (json.JSONDecodeError, AttributeError):
                message = data[:200].decode(errors="replace")
            raise TTSError(resp.status, message)
        carry = b""
        while True:
            data = resp.read1(65536)
            if not data:
                break
            data, carry = carry + data, b""
            if len(data) % 2:  # keep 16-bit samples whole
                data, carry = data[:-1], data[-1:]
            if data:
                yield data
    finally:
        conn.close()


def synthesize_stream(url: str, text: str, token: str | None = None, timeout: float = 60.0, **options) -> Iterator[bytes]:
    """Iterator of pcm_s16le mono 24 kHz byte strings as the server produces them. url: ws(s)://... (WebSocket, one
    connection per call; use TTSClient to reuse one) or http(s)://... (POST /tts/stream). options: seed, exaggeration,
    cfg_weight, temperature, cache, normalize, pause_sentence_ms, pause_clause_ms, lead_ms, max_words, best_of."""
    token = token if token is not None else os.environ.get("AZCALL_TTS_TOKEN")
    if url.startswith(("ws://", "wss://")):
        client = TTSClient(url, token=token, timeout=timeout)
        try:
            yield from client.stream(text, **options)
        finally:
            client.close()
    elif url.startswith(("http://", "https://")):
        yield from _http_stream(url, text, token, timeout, **options)
    else:
        raise ValueError(f"unsupported url {url!r}: use ws://, wss://, http:// or https://")


def save_wav(path: str, pcm: bytes, sr: int = SR) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text")
    parser.add_argument("--url", default=os.environ.get("AZCALL_LIVE_TTS_URL", "ws://127.0.0.1:8000/ws"))
    parser.add_argument("--token", default=None, help="default: $AZCALL_TTS_TOKEN")
    parser.add_argument("-o", "--out", default="tts.wav")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true", help="force synthesis (benchmarking)")
    parser.add_argument("--best-of", type=int, default=None, help="best of N complete takes (server default: 1)")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--play", action="store_true", help="play the result with afplay (macOS)")
    args = parser.parse_args()
    t0 = time.time()
    ttfc, parts = None, []
    extra = {"best_of": args.best_of} if args.best_of else {}
    for pcm in synthesize_stream(args.url, args.text, token=args.token, timeout=args.timeout, seed=args.seed,
                                 cache=not args.no_cache, **extra):
        if ttfc is None:
            ttfc = time.time() - t0
        parts.append(pcm)
    wall = time.time() - t0
    pcm = b"".join(parts)
    save_wav(args.out, pcm)
    audio_s = len(pcm) / 2 / SR
    print(json.dumps({"out": args.out, "ttfc_s": round(ttfc or wall, 3), "audio_s": round(audio_s, 3),
                      "wall_s": round(wall, 3), "rtf": round(wall / max(audio_s, 1e-3), 3), "frames": len(parts)}))
    if args.play and sys.platform == "darwin":
        subprocess.run(["afplay", args.out], check=False)


if __name__ == "__main__":
    main()
