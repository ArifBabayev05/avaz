"""Hooks used by the internal demo (tools/demo): persona from a file, greeting override, and the remote product voice
(AZCALL_LIVE_CB_REMOTE -> tools/tts-server POST /tts) - with a fake HTTP server, no model.
Run: .venv/bin/python -m pytest tools/live-agent -q"""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402
from test_chatterbox_path import cb  # noqa: E402,F401  (fixture)


def fresh_server(monkeypatch, **env):
    """Import server.py as a new module with the given env (module-level settings are read at import)."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location(f"server_demo_{len(env)}_{id(env)}", HERE / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_persona_file_is_used_and_env_text_wins(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("AZCALL_LIVE_PERSONA", raising=False)
    f = tmp_path / "persona.txt"
    f.write_text("Sən Kontakt.az operatorusan.\n\nFAKTLAR\n{facts.az.txt faylı}", encoding="utf-8")
    mod = fresh_server(monkeypatch, AZCALL_LIVE_PERSONA_FILE=str(f))
    assert mod.PERSONA.startswith("Sən Kontakt.az operatorusan.")
    prompt = mod.system_prompt()
    assert "{facts" not in prompt and "İş saatları" in prompt  # the placeholder is filled from facts.az.txt
    mod2 = fresh_server(monkeypatch, AZCALL_LIVE_PERSONA_FILE=str(f), AZCALL_LIVE_PERSONA="Başqa persona.")
    assert mod2.PERSONA == "Başqa persona."


def test_default_persona_unchanged_without_env(monkeypatch) -> None:
    monkeypatch.delenv("AZCALL_LIVE_PERSONA", raising=False)
    monkeypatch.delenv("AZCALL_LIVE_PERSONA_FILE", raising=False)
    mod = fresh_server(monkeypatch)
    assert mod.PERSONA == mod.PERSONA_AZ


def test_greeting_override(monkeypatch) -> None:
    mod = fresh_server(monkeypatch, AZCALL_LIVE_GREETING="Salam, Kontakt! | Buyurun, dinləyirəm. |")
    assert mod.CLIP_SETS["GREETING"] == ("GREETING", ["Salam, Kontakt!", "Buyurun, dinləyirəm."])
    assert server.CLIP_SETS["GREETING"][1][0].startswith("Kontakt, salam!")  # the default module is untouched


def _wav(seconds: float, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        t = np.arange(int(seconds * sr)) / sr
        w.writeframes((0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


@pytest.fixture
def fake_tts():
    """A stand-in for tools/tts-server: POST /tts answers a WAV of 65 ms per character (or `short`/`status`)."""
    state = {"requests": [], "short": False, "status": 200}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):  # /health
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, body))
            if state["status"] != 200:
                self.send_response(state["status"])
                self.end_headers()
                self.wfile.write(b'{"error": "busy"}')
                return
            data = _wav(0.1 if state["short"] else 0.065 * len(body["text"]))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()


def test_remote_chunk_uses_the_tts_server_and_the_cache(cb, monkeypatch, fake_tts) -> None:  # noqa: F811
    monkeypatch.setenv("AZCALL_LIVE_CB_REMOTE", fake_tts["url"] + "/")
    text = "Bəli, sifarişinizi yoxladım."
    pcm = server.cb_chunk_pcm(text, seed=3)
    assert len(pcm) / 2 / server.OUT_SR == pytest.approx(0.065 * len(server.cb_normalize(text)), abs=0.01)
    path, body = fake_tts["requests"][0]
    assert path == "/tts"
    assert body["normalize"] is False and body["lead_ms"] == 0 and body["seed"] == 3
    assert body["exaggeration"] == 0.5 and body["cfg_weight"] == 0.5
    assert cb["engine"].calls == []  # the in-process engine is never used
    assert server.cb_chunk_pcm(text, seed=3) == pcm  # second time from the chunk cache
    assert len(fake_tts["requests"]) == 1


def test_remote_implausible_take_is_not_cached_and_errors_skip_the_chunk(cb, monkeypatch, fake_tts) -> None:  # noqa: F811
    monkeypatch.setenv("AZCALL_LIVE_CB_REMOTE", fake_tts["url"])
    fake_tts["short"] = True
    text = "Bu cümlə kifayət qədər uzundur və qısa cavab şübhəlidir."
    assert server.cb_chunk_pcm(text) != b""
    server.cb_chunk_pcm(text)
    assert len(fake_tts["requests"]) == 2  # not cached
    fake_tts["short"], fake_tts["status"] = False, 503
    assert server.cb_chunk_pcm("Tamamilə başqa cümlə.") == b""  # a busy/dead server: the chunk is skipped


def test_remote_wait(monkeypatch, fake_tts) -> None:
    monkeypatch.setenv("AZCALL_LIVE_CB_REMOTE", fake_tts["url"])
    assert server.cb_remote_wait(5)
    monkeypatch.setenv("AZCALL_LIVE_CB_REMOTE", "http://127.0.0.1:9")
    assert not server.cb_remote_wait(0.5)


def test_fewshot_switch(monkeypatch) -> None:
    assert fresh_server(monkeypatch).FEWSHOT_ON
    assert not fresh_server(monkeypatch, AZCALL_LIVE_FEWSHOT="0").FEWSHOT_ON
