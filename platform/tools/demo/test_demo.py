"""tools/demo tests without models: login/session/CSRF, throttling, job queue (FIFO, limits, owner-only results, upload
deletion, live pause), upload limits, role decision and the mono turn grouping.
Run: work/venvs/local-ai/bin/python -m pytest tools/demo -q"""
from __future__ import annotations

import io
import os
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("AZCALL_DEMO_DIR", str(Path("/tmp") / f"azcall-demo-test-{os.getpid()}"))
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

PW = "sinaq-şifrə-123"


def wav_bytes(seconds: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.sin(np.arange(int(seconds * sr)) / 10) * 3000).astype(np.int16).tobytes())
    return buf.getvalue()


class FakeRunner:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.seen: list[tuple[str, bool]] = []

    def __call__(self, job: server.Job) -> None:
        self.seen.append((job.kind, job.upload is not None and job.upload.exists()))
        job.stage, job.progress = "işləyir", 0.5
        assert self.release.wait(10)
        if job.kind == "tts":
            job.audio = server._wav(b"\0\0" * 2400)
        job.result = {"ok": True, "kind": job.kind}


@pytest.fixture
def app_client():
    runner = FakeRunner()
    app = server.create_app(server.Auth(PW), runner=runner)
    with TestClient(app) as c:
        yield c, runner, app


def login(c, pw=PW):
    return c.post("/login", data={"password": pw}, follow_redirects=False)


def wait_state(c, job_id, state, timeout=5.0):
    t = time.time()
    while time.time() - t < timeout:
        v = c.get(f"/api/jobs/{job_id}").json()
        if v["state"] == state:
            return v
        time.sleep(0.05)
    raise AssertionError(f"job never reached {state}: {v}")


def test_refuses_to_start_without_password() -> None:
    with pytest.raises(SystemExit):
        server.Auth("")
    with pytest.raises(SystemExit):
        server.Auth("short")


def test_everything_needs_login(app_client) -> None:
    c, _, _ = app_client
    # "/" is the studio when tools/studio/public exists: it is public and shows its own login view (data needs /api)
    root = c.get("/", follow_redirects=False).status_code
    assert root == (200 if (server.STUDIO / "index.html").is_file() else 303)
    assert c.get("/classic", follow_redirects=False).status_code == 303
    assert c.get("/api/status").status_code == 401
    assert c.get("/live/", follow_redirects=False).status_code == 303
    assert c.post("/api/tts", json={"text": "salam"}, headers={"X-Demo": "1"}).status_code == 401
    assert login(c, "yanlış").headers["location"] == "/login?error=1"
    r = login(c)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/").status_code == 200


def test_forged_and_expired_cookies_are_rejected() -> None:
    auth = server.Auth(PW)
    token = auth.issue()
    assert auth.verify(token)
    sid, exp, sig = token.split(".")
    assert auth.verify(f"{sid}.{int(exp) + 999}.{sig}") is None
    assert auth.verify(token, now=time.time() + server.SESSION_S + 10) is None
    assert server.Auth(PW).verify(token) is None  # another process secret


def test_login_throttle() -> None:
    auth = server.Auth(PW)
    for _ in range(5):
        assert not auth.throttled("1.2.3.4")
        auth.failed("1.2.3.4")
    assert auth.throttled("1.2.3.4")
    assert not auth.throttled("5.6.7.8")
    assert not auth.throttled("1.2.3.4", now=time.time() + 601)


def test_post_needs_csrf_header(app_client) -> None:
    c, _, _ = app_client
    login(c)
    assert c.post("/api/tts", json={"text": "salam"}).status_code == 403


def test_tts_job_flow_and_owner_only(app_client) -> None:
    c, runner, app = app_client
    login(c)
    v = c.post("/api/tts", json={"text": "Salam, necəsiniz?"}, headers={"X-Demo": "1"}).json()
    assert v["state"] in ("queued", "running") and v["estimate_s"] > 3
    wait_state(c, v["id"], "running")
    runner.release.set()
    done = wait_state(c, v["id"], "done")
    assert done["result"]["kind"] == "tts"
    audio = c.get(f"/api/jobs/{v['id']}/audio?download=1")
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF" and "attachment" in audio.headers["content-disposition"]
    other = TestClient(app)
    login(other)
    assert other.get(f"/api/jobs/{v['id']}").status_code == 404  # another session cannot read it


def test_tts_text_limits(app_client) -> None:
    c, _, _ = app_client
    login(c)
    h = {"X-Demo": "1"}
    assert c.post("/api/tts", json={"text": "   "}, headers=h).status_code == 400
    assert c.post("/api/tts", json={"text": "a" * (server.MAX_TTS_CHARS + 1)}, headers=h).status_code == 400


def test_queue_is_fifo_with_positions_and_per_session_limit(app_client) -> None:
    c, runner, app = app_client
    login(c)
    h = {"X-Demo": "1"}
    a = c.post("/api/tts", json={"text": "bir"}, headers=h).json()
    wait_state(c, a["id"], "running")
    b = c.post("/api/tts", json={"text": "iki"}, headers=h).json()
    assert b["state"] == "queued" and b["position"] == 1
    r = c.post("/api/tts", json={"text": "üç"}, headers=h)
    assert r.status_code == 429  # two active jobs per session
    other = TestClient(app)
    login(other)
    d = other.post("/api/tts", json={"text": "dörd"}, headers=h).json()
    assert d["position"] == 2 and d["remaining_s"] > b["estimate_s"]
    runner.release.set()
    wait_state(c, b["id"], "done")
    wait_state(other, d["id"], "done")


def test_upload_is_processed_then_deleted(app_client) -> None:
    c, runner, app = app_client
    login(c)
    runner.release.set()
    v = c.post("/api/call", content=wav_bytes(2.0), headers={"X-Demo": "1", "X-Filename": "z%C9%99ng.wav"}).json()
    assert v["kind"] == "call"
    wait_state(c, v["id"], "done")
    assert runner.seen == [("call", True)]  # the runner saw the file ...
    assert list(server.UPLOADS.glob("*")) == []  # ... and it is gone afterwards


def test_upload_limits(app_client, monkeypatch) -> None:
    c, _, _ = app_client
    login(c)
    h = {"X-Demo": "1", "X-Filename": "x.wav"}
    assert c.post("/api/stt", content=b"not audio" * 200, headers=h).status_code == 400
    assert c.post("/api/stt", content=b"", headers=h).status_code == 400
    monkeypatch.setattr(server, "MAX_UPLOAD", 10_000)
    assert c.post("/api/stt", content=wav_bytes(2.0), headers=h).status_code == 413
    assert list(server.UPLOADS.glob("*")) == []


def test_live_call_pauses_the_queue(app_client) -> None:
    c, runner, app = app_client
    login(c)
    runner.release.set()
    q = app.state.queue
    q.live_active = 1
    v = c.post("/api/tts", json={"text": "salam"}, headers={"X-Demo": "1"}).json()
    time.sleep(0.3)
    v = c.get(f"/api/jobs/{v['id']}").json()
    assert v["state"] == "queued" and v["paused_for_live"]
    q.live_active = 0
    q._notify()
    wait_state(c, v["id"], "done")


def test_live_page_points_at_the_proxy(app_client) -> None:
    c, _, _ = app_client
    login(c)
    html = c.get("/live/").text
    assert 'location.host + "/live/ws"' in html and 'location.host + "/ws"' not in html


def test_live_ws_requires_login(app_client) -> None:
    c, _, _ = app_client
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/live/ws") as ws:
            ws.receive_text()


# ---------------------------------------------------------------------------------------------- calls.py (no models)
def test_role_decision_stereo() -> None:
    import calls

    texts = {0: "Hə, salam. Sifarişim gəlməyib, öyrənmək istəyirəm.",
             1: "Kontakt çağrı mərkəzi, buyurun, sizi dinləyirəm. Necə kömək edə bilərəm?"}
    d = calls.decide_roles(texts, {0: 3.0, 1: 0.4}, {0: 10.0, 1: 12.0}, stereo=True)
    assert d.operator == 1 and d.strength == "high"
    assert any("2-ci kanal" in r for r in d.reasons)
    weak = calls.decide_roles({0: "Bəli.", 1: "Hə."}, {0: 0.5, 1: 1.0}, {0: 1, 1: 1}, stereo=False)
    assert weak.strength == "low" and weak.operator == 0  # first speaker wins the tie, but it is flagged
    assert calls.decide_roles({0: "salam"}, {0: 0}, {0: 1}, stereo=False).operator is None


def test_mono_turn_grouping_flags_weak_evidence() -> None:
    import calls

    W = calls.E.models.Word
    words = [W(0.0, 0.5, " Salam,", 0.9, speaker=0, attribution="diarization_assigned"),
             W(0.5, 1.0, " buyurun.", 0.9, speaker=0, attribution="diarization_assigned"),
             W(1.5, 2.0, " Hə.", 0.9, speaker=1, attribution="diarization_assigned"),
             W(2.5, 3.5, " Sifarişim", 0.9, speaker=0, attribution="unassigned_gap")]
    scores = np.full(40, 0.5)
    scores[15:20] = 0.02
    turns = calls._group_turns(words, scores, mono=True)
    assert [t["speaker"] for t in turns] == [0, 1, 0]
    assert turns[0]["speaker_certain"] and turns[0]["text"] == "Salam, buyurun."
    assert not turns[1]["speaker_certain"] and "səs fərqi zəifdir" in turns[1]["why"]
    assert not turns[2]["speaker_certain"]


def test_login_json_for_the_studio(app_client) -> None:
    c, _, _ = app_client
    h = {"Accept": "application/json"}
    r = c.post("/login", data={"password": "yanlış"}, headers=h)
    assert r.status_code == 401 and r.json()["error"]
    r = c.post("/login", data={"password": PW}, headers=h)
    assert r.status_code == 200 and r.json() == {"ok": True} and "httponly" in r.headers["set-cookie"].lower()
    assert c.get("/api/status").status_code == 200
