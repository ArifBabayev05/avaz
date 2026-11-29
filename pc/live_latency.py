"""Scripted caller for the live agent: streams synthetic customer turns over the agent's WebSocket in real time (20 ms
frames, like the browser) and measures what the caller hears after he stops talking:
  ack_s    first audio of any kind (acknowledgement clip such as "Bir saniyə")
  reply_s  first audio of the actual answer
  stt_ms   the agent's own STT time, plus the agent's first_audio_ms metric (reply start measured inside the server)
Run in WSL: ~/azcall/venv/bin/python live_latency.py [--url ws://127.0.0.1:8095/ws] [--tag name] [--turns N]
Results: eval/live_latency/<tag>.json. Caller audio is synthesised once with the tts-server (female2) and cached.
"""
import argparse
import asyncio
import io
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

HERE = Path(__file__).resolve().parent
CACHE = HERE / "eval" / "live_caller"
OUT = HERE / "eval" / "live_latency"
SR, OUT_SR, FRAME = 16000, 24000, 320
K_FILLER, K_REPLY, K_GREETING, K_UNHEARD, K_RESUME = 0, 1, 2, 3, 4

# one call, typical of the demo: an order question, a follow-up, a short answer, an instalment question, a closing
CALLER = [
    "Salam, mən iki gün əvvəl telefon sifariş etmişdim, hələ gəlməyib.",
    "Sifariş nömrəsi yüz iyirmi üç dörd yüz əlli altıdır.",
    "Bəli, ünvan düzdür.",
    "Bəs bu telefonu hissə-hissə ödəmək olar? Neçə aylıq kredit var?",
    "Yaxşı, çox sağ olun, kömək etdiniz.",
]


def caller_audio(i: int, text: str, tts: str) -> np.ndarray:
    path = CACHE / f"c{i}.wav"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(tts + "/tts", data=json.dumps({"text": text, "voice": "female2"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            y, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
        y = np.interp(np.arange(0, len(y), sr / SR), np.arange(len(y)), y).astype(np.float32)
        sf.write(path, y, SR)
    y, _ = sf.read(path, dtype="float32")
    return y


def frames(y: np.ndarray):
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    pcm = np.concatenate([pcm, np.zeros((-len(pcm)) % FRAME, np.int16)])
    for i in range(0, len(pcm), FRAME):
        yield pcm[i:i + FRAME].tobytes()


SILENCE = np.zeros(FRAME, np.int16).tobytes()


async def run(args) -> dict:
    events: list[tuple[float, str, dict]] = []
    play_until = [0.0]

    async with websockets.connect(args.url, max_size=None) as ws:
        async def receiver():
            async for msg in ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    gen, seq, kind, flags = struct.unpack("<IHBB", msg[:8])
                    dur = (len(msg) - 8) / 2 / OUT_SR
                    play_until[0] = max(play_until[0], now) + dur
                    events.append((now, "audio", {"kind": kind, "seq": seq, "dur": dur}))
                else:
                    events.append((now, "json", json.loads(msg)))

        rx = asyncio.create_task(receiver())
        mic = {"queue": []}

        async def sender():  # the microphone never stops: silence between turns, like the browser
            t0 = time.perf_counter()
            n = 0
            while True:
                data = mic["queue"].pop(0) if mic["queue"] else SILENCE
                await ws.send(data)
                n += 1
                await asyncio.sleep(max(0.0, t0 + n * 0.02 - time.perf_counter()))
                if data is not SILENCE and not mic["queue"]:
                    mic["last_speech"] = time.perf_counter()

        tx = asyncio.create_task(sender())

        async def wait_quiet(min_quiet=0.8, timeout=60.0):
            """Until the agent's audio has finished playing (by our playback model) and nothing new arrived."""
            t_end = time.perf_counter() + timeout
            while time.perf_counter() < t_end:
                if time.perf_counter() > play_until[0] + min_quiet and (
                        not events or time.perf_counter() - events[-1][0] > min_quiet):
                    return
                await asyncio.sleep(0.1)

        await asyncio.sleep(1.0)
        await wait_quiet(1.0)
        turns = []
        for i, text in enumerate(CALLER[:args.turns]):
            y = caller_audio(i, text, args.tts)
            mic.pop("last_speech", None)
            k0 = len(events)
            mic["queue"] = list(frames(y))
            while "last_speech" not in mic:
                await asyncio.sleep(0.01)
            t_end = mic["last_speech"]
            # the reply is over when agent_done arrived after the caller stopped (or only 'listening': no reply,
            # e.g. a backchannel) and its audio has played out
            t_lim = t_end + 30
            while time.perf_counter() < t_lim:
                late = [d.get("type") for t, k, d in events[k0:] if t >= t_end and k == "json"]
                if "agent_done" in late or ("listening" in late and time.perf_counter() > t_end + 8):
                    break
                await asyncio.sleep(0.05)
            await wait_quiet(1.2, timeout=45)
            ev = events[k0:]
            after = [(t, k, d) for t, k, d in ev if t >= t_end]
            first_any = next((t for t, k, d in after if k == "audio"), None)
            first_reply = next((t for t, k, d in after if k == "audio" and d["kind"] in (K_REPLY, K_RESUME)), None)
            user = next((d for t, k, d in reversed(ev) if k == "json" and d.get("type") == "user_text"), {})
            user_t = next((t for t, k, d in ev if k == "json" and d.get("type") == "user_text"), None)
            metric = next((d.get("first_audio_ms") for t, k, d in ev if k == "json" and d.get("type") == "metric"), None)
            agent = " ".join(d.get("text", "") for t, k, d in ev if k == "json" and d.get("type") == "agent_text")
            reply_audio = sum(d["dur"] for t, k, d in ev if k == "audio" and d["kind"] in (K_REPLY, K_RESUME))
            row = {"turn": i + 1, "caller": text, "heard": user.get("text"), "stt_ms": user.get("stt_ms"),
                   "user_text_s": round(user_t - t_end, 2) if user_t else None,
                   "ack_s": round(first_any - t_end, 2) if first_any else None,
                   "reply_s": round(first_reply - t_end, 2) if first_reply else None,
                   "server_first_audio_ms": metric, "reply_audio_s": round(reply_audio, 1), "agent": agent}
            turns.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        tx.cancel()
        rx.cancel()
    return {"tag": args.tag, "url": args.url, "turns": turns}


def busy() -> bool:
    """A real caller on the public demo (it counts its own live calls): a test call next to it would slow both down."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:8900/api/status", timeout=5) as r:
            return json.loads(r.read()).get("queue", {}).get("live_active", 0) > 0
    except Exception:  # noqa: BLE001 - demo app down: nobody can be calling through it
        return False


def main():
    if busy():
        raise SystemExit("someone is on a live call right now: not testing")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8095/ws")
    ap.add_argument("--tts", default="http://127.0.0.1:8000")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--turns", type=int, default=len(CALLER))
    args = ap.parse_args()
    res = asyncio.run(run(args))
    rs = [t["reply_s"] for t in res["turns"] if t["reply_s"] is not None]
    acks = [t["ack_s"] for t in res["turns"] if t["ack_s"] is not None]
    res["summary"] = {"reply_s_median": float(np.median(rs)) if rs else None, "reply_s_max": max(rs) if rs else None,
                      "ack_s_median": float(np.median(acks)) if acks else None}
    print("SUMMARY", json.dumps(res["summary"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
