"""Scripted speech-to-speech round trip through the demo's live-agent proxy (ws://.../live/ws), like a browser would do:
log in, open the call, wait for the greeting, stream a 16 kHz utterance in real time (20 ms frames), then measure
end-of-speech -> transcript, -> first filler audio, -> first reply audio, -> reply done. Saves everything the agent said
to <out>.wav and prints the texts (only test utterances; never use real calls here).

Usage: AZCALL_DEMO_PASSWORD=... work/venvs/local-ai/bin/python tools/demo/live_probe.py utterance.wav [more.wav ...]
       [--url http://127.0.0.1:8900] [--out ~/AzCallLocal/demo/testdata/live-probe]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np


def login(url: str, password: str) -> str:
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(url + "/login", data=urllib.parse.urlencode({"password": password}).encode())
    except urllib.error.HTTPError as e:
        cookie = e.headers.get("set-cookie", "")
        if e.code == 303 and cookie:
            return cookie.split(";")[0]
    raise SystemExit("login failed")


def load16k(path: str) -> bytes:
    with wave.open(path) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    if ch == 2:
        x = x.reshape(-1, 2).mean(1)
    if sr != 16000:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)), x)
    return x.astype(np.int16).tobytes()


async def run(args) -> None:
    from websockets.asyncio.client import connect

    cookie = login(args.url, os.environ["AZCALL_DEMO_PASSWORD"])
    ws_url = args.url.replace("http", "ws", 1) + "/live/ws"
    out_audio: list[bytes] = []
    report = []
    async with connect(ws_url, additional_headers={"Cookie": cookie, "Origin": args.url}, max_size=1 << 22) as ws:
        events: asyncio.Queue = asyncio.Queue()

        async def reader():
            async for m in ws:
                t = time.perf_counter()
                if isinstance(m, bytes):
                    gen, seq, kind, flags = struct.unpack("<IHBB", m[:8])
                    out_audio.append(m[8:])
                    await events.put((t, "audio", {"kind": kind, "seq": seq, "bytes": len(m) - 8}))
                else:
                    await events.put((t, "json", json.loads(m)))

        rt = asyncio.ensure_future(reader())
        t_open = time.perf_counter()
        # greeting: wait for 'listening'
        while True:
            t, typ, ev = await asyncio.wait_for(events.get(), 120)
            if typ == "json" and ev.get("type") == "call_end":
                raise SystemExit(f"call refused: {ev}")
            if typ == "json" and ev.get("type") == "listening":
                print(f"greeting played, listening after {t - t_open:.1f}s")
                break
        await asyncio.sleep(4)  # let the greeting finish playing (a real caller would not talk over it)
        silence = b"\0\0" * 320
        for path in args.audio:
            pcm = load16k(path)
            frames = [pcm[i:i + 640] for i in range(0, len(pcm), 640)]
            t0 = time.perf_counter()
            for k, f in enumerate([silence] * 15 + frames + [silence] * 60):
                await ws.send(f.ljust(640, b"\0"))
                if k == 15 + len(frames) - 1:
                    t_end = time.perf_counter()
                await asyncio.sleep(max(0, t0 + (k + 1) * 0.02 - time.perf_counter()))
            got = {"file": Path(path).name, "speech_s": round(len(pcm) / 32000, 2), "agent_text": []}
            # keep feeding silence while waiting for the reply to finish
            async def feeder():
                while True:
                    await ws.send(silence)
                    await asyncio.sleep(0.02)

            ft = asyncio.ensure_future(feeder())
            deadline = time.perf_counter() + 90
            while time.perf_counter() < deadline:
                try:
                    t, typ, ev = await asyncio.wait_for(events.get(), max(0.1, deadline - time.perf_counter()))
                except asyncio.TimeoutError:
                    break
                dt = round(t - t_end, 2)
                if typ == "json":
                    if ev.get("type") == "user_text":
                        got["transcript"], got["t_transcript_s"] = ev.get("text"), dt
                        got["stt_ms"], got["stt_total_ms"] = ev.get("stt_ms"), ev.get("stt_total_ms")
                    elif ev.get("type") == "agent_text":
                        got["agent_text"].append(ev.get("text"))
                    elif ev.get("type") == "agent_done":
                        got["t_done_s"] = dt
                        break
                    elif ev.get("type") == "call_end":
                        got["call_end"] = ev
                        break
                elif ev["kind"] == 0 and "t_filler_s" not in got:
                    got["t_filler_s"] = dt
                elif ev["kind"] == 1 and "t_first_reply_audio_s" not in got:
                    got["t_first_reply_audio_s"] = dt
            ft.cancel()
            report.append(got)
            print(json.dumps(got, ensure_ascii=False))
            await asyncio.sleep(8)
        rt.cancel()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out.with_suffix(".wav")), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"".join(out_audio))
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8900")
    ap.add_argument("--out", default="~/AzCallLocal/demo/testdata/live-probe")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
