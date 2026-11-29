"""E2E check of the live agent: send a synthesized Azerbaijani utterance as 16 kHz mic frames, print STT/LLM/TTS events."""
import asyncio
import json
import struct
import sys
import wave

import numpy as np
import websockets

SRC = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\user\Desktop\Projects\Avaz\tts-output\test3.wav"


def load16k(path):
    w = wave.open(path)
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    sr = w.getframerate()
    n = int(len(x) * 16000 / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)


async def main():
    pcm = load16k(SRC)
    pcm = np.concatenate([np.zeros(8000, np.int16), pcm, np.zeros(16000 * 2, np.int16)])  # lead + trailing silence
    audio_bytes = 0
    async with websockets.connect("ws://127.0.0.1:8095/ws", max_size=None) as ws:
        async def reader():
            nonlocal audio_bytes
            async for m in ws:
                if isinstance(m, bytes):
                    audio_bytes += len(m) - 8
                else:
                    d = json.loads(m)
                    if d.get("type") in ("user_text", "agent_text", "metric", "ready", "agent_done", "error"):
                        print(json.dumps(d, ensure_ascii=False)[:260], flush=True)

        task = asyncio.create_task(reader())
        await asyncio.sleep(6)  # greeting plays first
        for i in range(0, len(pcm) - 320, 320):
            await ws.send(pcm[i:i + 320].tobytes())
            await asyncio.sleep(0.02)
        await asyncio.sleep(25)
        print("audio_bytes_received:", audio_bytes)
        task.cancel()


asyncio.run(main())
