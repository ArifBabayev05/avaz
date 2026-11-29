"""Chatterbox (native voice) path of the live agent, with a fake engine - no model is loaded:
product defaults, chunk planner (<= 14 words, digit breaks -> commas, nothing-to-say chunks dropped), voice tag /
fingerprint / cache keys, the duration guard (0.042 s/char early stop, babble cap) with retries that a barge-in stops,
the disk chunk cache, lead-in + fade-in, native clip keys (venv independent) and the MMS fallback, native_clips.py's
STT-verified, idempotent clip bank, and the reply pipeline streaming chunk by chunk (first audio before the last chunk
is synthesised; queued chunks cancelled on barge-in).
Run: .venv/bin/python -m pytest tools/live-agent -q

Benchmark with the REAL product voice (loads the model -> hold the Apple-GPU lock):
  scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/live-agent/test_chatterbox_path.py --bench [--stt]
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # --bench runs in the ML venv (work/venvs/local-ai), which has no pytest
    pytest = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402
from az_tts_norm import speakable, speech_register  # noqa: E402

SR = server.OUT_SR
REPLY = ("Aydındır, sifarişinizi yoxladım. Kuryer bu gün saat altıya qədər çatdıracaq, gecikmə olsa, sizə zəng "
         "edəcəyik, narahat olmayın, hər şey qaydasındadır.")


# ---------------------------------------------------------------------------------------------- fixtures
class FakeEngine:
    """generate() -> (1, N) float32 tone, 65 ms per character (above the 0.042 s/char guard) unless `short` says the
    call should early-stop (0.1 s). Records (text, kwargs, t_start, t_end) when a call returns; `started` counts calls
    that entered. `hold` maps a call index to a threading.Event the call waits for (deterministic ordering in tests)."""

    sr = 24000

    def __init__(self, delay: float = 0.0, short=lambda call_index, text: False, hold=None) -> None:
        self.delay, self.short, self.calls, self.hold, self.started = delay, short, [], dict(hold or {}), 0

    def generate(self, text, **kwargs):
        t0 = time.perf_counter()
        index, self.started = self.started, self.started + 1
        if index in self.hold:
            assert self.hold[index].wait(timeout=60), f"engine call {index} was never released"
        time.sleep(self.delay)
        n = int((0.1 if self.short(len(self.calls), text) else 0.065 * len(text)) * self.sr)
        self.calls.append((text, kwargs, t0, time.perf_counter()))
        t = np.arange(n) / self.sr
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[None, :]


def cb(tmp_path, monkeypatch):
    """A fake v4 checkpoint dir + reference + caches under tmp_path, the fake engine in server._cb."""
    ckpt = tmp_path / "ckpt-az-t3-v4-best"
    ckpt.mkdir()
    (ckpt / "t3_mtl23ls_v2.safetensors").write_bytes(b"weights-v4")
    (ckpt / "export.json").write_text(json.dumps({"step": 10000, "args": {"out": "/content/drive/runs/az-t3-v4"}}))
    ref = tmp_path / "arif.wav"
    ref.write_bytes(b"RIFF-ref")
    for name in ("EXAGGERATION", "CFG", "TEMPERATURE", "REPETITION_PENALTY", "TEMPO", "TAG", "MAX_WORDS", "RETRIES",
                 "BREAK_SPLIT_MS", "CACHE_MB"):
        monkeypatch.delenv(f"AZCALL_LIVE_CB_{name}", raising=False)
    monkeypatch.setenv("AZCALL_LIVE_CB_CKPT", str(ckpt))
    monkeypatch.setenv("AZCALL_LIVE_CB_REF", str(ref))
    monkeypatch.setenv("AZCALL_LIVE_CB_CACHE", str(tmp_path / "chunks"))
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path / "clipcache")
    monkeypatch.setattr(server, "_md5_memo", {})
    monkeypatch.setattr(server, "_cb_cache_state", {"writes": 0})
    engine = FakeEngine()
    monkeypatch.setattr(server, "_cb", {"engine": engine, "normalize": server._lower, "change_tempo": None})
    monkeypatch.setattr(server, "LOCAL_TTS", "chatterbox")
    return {"engine": engine, "ckpt": ckpt, "ref": ref, "tmp": tmp_path}


if pytest is not None:
    cb = pytest.fixture(cb)


def plan_of(text: str, **kw) -> list[tuple[str, int | None]]:
    return server.cb_plan(server.build_ssml(speech_register(speakable(text)), "DEFAULT", 0), **kw)


# ---------------------------------------------------------------------------------------------- product defaults
def test_product_voice_defaults(monkeypatch) -> None:
    for name in ("CKPT", "REF", "EXAGGERATION", "CFG", "TEMPERATURE", "REPETITION_PENALTY", "TEMPO"):
        monkeypatch.delenv(f"AZCALL_LIVE_CB_{name}", raising=False)
    s = server.cb_settings()
    assert s["ckpt"].endswith("work/tts-eval/ckpt-az-t3-v4-best")
    assert s["ref"].endswith("work/tts-data/chatterbox-v1/refs/arif.wav")
    assert (s["language"], s["exaggeration"], s["cfg_weight"], s["temperature"], s["tempo"]) == ("az", 0.5, 0.5, 0.8, 1.0)


def test_lead_and_fade_defaults() -> None:
    import os

    if "AZCALL_LIVE_CB_LEAD_MS" not in os.environ:
        assert server.CB_LEAD_MS == 150
    if "AZCALL_LIVE_CB_FADE_MS" not in os.environ:
        assert server.CB_FADE_MS == 15


# ---------------------------------------------------------------------------------------------- chunker
def test_chunks_respect_max_words_and_keep_every_word() -> None:
    text = ("Sifarişiniz dünən anbardan çıxıb, bu gün kuryerə verilib, axşam saat altıdan doqquza qədər ünvanınıza "
            "çatdırılacaq, kuryer gəlməmişdən əvvəl sizə zəng edəcək. Başqa sualınız var?")
    chunks = server.cb_chunks(text)
    assert all(len(c.split()) <= 14 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    assert chunks[-1] == "Başqa sualınız var?"
    assert all(c.endswith((",", ".", "?")) for c in chunks)  # long sentence cut at clause marks only


def test_comma_less_run_is_split_into_equal_groups() -> None:
    text = " ".join(f"söz{i}" for i in range(30)) + "."
    chunks = server.cb_chunks(text)
    assert [len(c.split()) for c in chunks] == [10, 10, 10]
    plan = plan_of(text)
    assert [p for _, p in plan] == [40, 40, None]  # mid-clause joints get 40 ms, the end follows punctuation


def test_tiny_pieces_are_joined_but_sentences_stay_apart_live() -> None:
    assert server.cb_chunks("Bəli. Sifarişiniz bu gün kuryerdədir.") == ["Bəli. Sifarişiniz bu gün kuryerdədir."]
    assert server.cb_chunks("Hə.") == ["Hə."]
    assert server.cb_chunks("Çatdırılma pulsuzdur, iki gün çəkir. Sifarişi indi rəsmiləşdirək?") == [
        "Çatdırılma pulsuzdur, iki gün çəkir.", "Sifarişi indi rəsmiləşdirək?"]
    # a trailing micro-sentence goes back to its predecessor
    assert server.cb_chunks("Sifarişiniz bu gün kuryerdədir. Sağ olun.") == ["Sifarişiniz bu gün kuryerdədir. Sağ olun."]
    # clips: whole sentences packed for one intonation
    assert server.cb_chunks("Bağışlayın, səsiniz çox zəif gəlir. Bir az yüksək və aydın deyə bilərsiniz?", pack=True) == [
        "Bağışlayın, səsiniz çox zəif gəlir. Bir az yüksək və aydın deyə bilərsiniz?"]


def test_digit_breaks_become_commas_in_one_generation() -> None:
    b90, b160 = '<break time="90ms"/>', '<break time="160ms"/>'
    ssml = server.build_ssml(f"Sifariş nömrəniz dörd {b90} beş {b90} yeddi {b90} iki {b90} bir, düzdür?", "DEFAULT", 0)
    assert server.cb_plan(ssml) == [("Sifariş nömrəniz dörd, beş, yeddi, iki, bir, düzdür?", None)]
    ssml = server.build_ssml(f"Nömrəmiz sıfır əlli {b160} yüz iyirmi üç {b160} qırx beş, zəng edin.", "DEFAULT", 0)
    assert server.cb_plan(ssml) == [("Nömrəmiz sıfır əlli, yüz iyirmi üç, qırx beş, zəng edin.", None)]
    # whatever speakable() does to digits, a phone number stays ONE generation without SSML left in it
    plan = plan_of("Telefon nömrəmiz 050 123 45 67, zəng edin.")
    assert len(plan) == 1 and "<" not in plan[0][0] and not any(ch.isdigit() for ch in plan[0][0])


def test_ack_merge_break_and_long_breaks() -> None:
    body = ' <break time="220ms"/> '.join(speech_register(speakable(t)) for t in ("Bəli.", "Sifarişiniz gəlib."))
    assert server.cb_plan(server.build_ssml(body, "DEFAULT", 0)) == [("Bəli. Sifarişiniz gəlib.", None)]
    ssml = server.build_ssml('Bir dəqiqə gözləyin. <break time="800ms"/> İndi baxıram.', "DEFAULT", 0)
    assert server.cb_plan(ssml) == [("Bir dəqiqə gözləyin.", 800), ("İndi baxıram.", None)]


# ---------------------------------------------------------------------------------------------- tag, fingerprint, keys
def test_voice_tag_names_the_v4_run(cb, monkeypatch) -> None:
    assert server.cb_tag() == "cb-az-t3-v4.s10000-arif-ex0.5-cfg0.5"
    monkeypatch.setenv("AZCALL_LIVE_CB_EXAGGERATION", "0.3")
    monkeypatch.setenv("AZCALL_LIVE_CB_TEMPO", "0.9")
    assert server.cb_tag() == "cb-az-t3-v4.s10000-arif-ex0.3-cfg0.5-x0.9"
    (cb["ckpt"] / "export.json").unlink()
    assert server.cb_tag().startswith("cb-az-t3-v4-arif-")  # directory name without ckpt-/-best
    monkeypatch.setenv("AZCALL_LIVE_CB_TAG", "my voice/v9")
    assert server.cb_tag() == "my_voice_v9"


def test_fingerprint_tracks_weights_and_is_memoised(cb) -> None:
    fp1 = server.cb_fingerprint()
    memo = json.loads((server.CACHE_DIR / "cb-md5.json").read_text())
    assert any(k.endswith(f"|{len(b'weights-v4')}|" + k.rsplit("|", 1)[1]) for k in memo)
    assert hashlib.md5(b"weights-v4").hexdigest() in memo.values()
    assert server.cb_fingerprint() == fp1
    (cb["ckpt"] / "t3_mtl23ls_v2.safetensors").write_bytes(b"weights-v5-retrained")
    assert server.cb_fingerprint() != fp1
    cb["ref"].write_bytes(b"RIFF-another-reference")
    fp3 = server.cb_fingerprint()
    assert fp3 not in (fp1,)


def test_chunk_key_covers_text_seed_settings_and_checkpoint() -> None:
    s = {"ckpt": "/a", "ref": "/r", "language": "az", "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8,
         "repetition_penalty": 1.2, "tempo": 1.0}
    base = server.cb_chunk_key("bəli.", 0, s, "fp")
    assert server.cb_chunk_key("bəli.", 0, dict(s, ckpt="/elsewhere"), "fp") == base  # content, not path
    variants = [server.cb_chunk_key("hə.", 0, s, "fp"), server.cb_chunk_key("bəli.", 1, s, "fp"),
                server.cb_chunk_key("bəli.", 0, s, "fp-v5")]
    variants += [server.cb_chunk_key("bəli.", 0, dict(s, **{k: v}), "fp") for k, v in
                 (("exaggeration", 0.3), ("cfg_weight", 0.3), ("temperature", 0.7), ("tempo", 0.9),
                  ("repetition_penalty", 1.3))]
    assert len({base, *variants}) == len(variants) + 1


def test_native_clip_paths_are_new_v4_keys(cb, monkeypatch) -> None:
    ack = server.build_ssml(speech_register(speakable("Bəli, bir saniyə.")), "ACK", "x")
    other_prosody = server.build_ssml(speech_register(speakable("Bəli, bir saniyə.")), "DEFAULT", "y")
    monkeypatch.setattr(server, "NATIVE_CLIPS", False)
    legacy = server.clip_cache_path(ack)
    assert legacy.name == hashlib.sha1((server.CLIP_VOICE + ack).encode()).hexdigest() + ".pcm"
    monkeypatch.setattr(server, "NATIVE_CLIPS", True)
    native = server.clip_cache_path(ack)
    assert native.name.startswith("cb-az-t3-v4.s10000-arif-ex0.5-cfg0.5-") and native != legacy
    assert server.clip_cache_path(other_prosody) == native  # engine/prosody independent: only the spoken text counts
    monkeypatch.setenv("AZCALL_LIVE_CB_CFG", "0.3")
    assert server.clip_cache_path(ack) != native


# ---------------------------------------------------------------------------------------------- retry + cache
def test_early_stop_retry_uses_next_seeds_and_keeps_the_longest() -> None:
    seen = []

    def gen(text, seed):
        seen.append(seed)
        return np.zeros(int({7: 0.05, 8: 0.2, 9: 1.0}.get(seed, 0.1) * 24000), dtype=np.float32)

    wav, attempts, ok = server.cb_generate(gen, "salam, eşidirəm.", 7, 3, 24000)  # 16 chars -> needs >= 0.672 s
    assert (seen, attempts, ok, len(wav)) == ([7, 8, 9], 3, True, 24000)
    seen.clear()
    wav, attempts, ok = server.cb_generate(gen, "x" * 100, 7, 2, 24000)
    assert (seen, attempts, ok, len(wav)) == ([7, 8, 9], 3, False, 24000)  # all short: the longest take


def test_chunk_cache_hit_skips_the_engine(cb) -> None:
    engine = cb["engine"]
    pcm = server.cb_chunk_pcm("Bəli, sifarişiniz gəlib.")
    assert len(engine.calls) == 1 and engine.calls[0][0] == "bəli, sifarişiniz gəlib."
    kwargs = engine.calls[0][1]
    assert kwargs == {"language_id": "az", "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8,
                      "repetition_penalty": 1.2}
    files = list((cb["tmp"] / "chunks").glob("*/*.pcm"))
    assert len(files) == 1 and files[0].read_bytes() == pcm
    t0 = time.perf_counter()
    assert server.cb_chunk_pcm("Bəli, sifarişiniz gəlib.") == pcm
    assert len(engine.calls) == 1 and time.perf_counter() - t0 < 0.5
    server.cb_chunk_pcm("Bəli, sifarişiniz gəlib.", use_cache=False)  # native_clips takes bypass the cache
    server.cb_chunk_pcm("Bəli, sifarişiniz gəlib.", seed=100)
    assert len(engine.calls) == 3


def test_early_stopped_chunk_is_retried_and_not_cached(cb, monkeypatch) -> None:
    engine = FakeEngine(short=lambda i, text: i < 2)  # two early stops, then a good take
    monkeypatch.setitem(server._cb, "engine", engine)
    pcm = server.cb_chunk_pcm("Sifarişiniz bu gün kuryerdədir.")
    assert len(engine.calls) == 3 and len(pcm) / 2 / SR > 1.5
    always_short = FakeEngine(short=lambda i, text: True)
    monkeypatch.setitem(server._cb, "engine", always_short)
    server.cb_chunk_pcm("Bu cümlə həmişə erkən dayanır.")
    assert len(always_short.calls) == 4  # first try + AZCALL_LIVE_CB_RETRIES (3)
    server.cb_chunk_pcm("Bu cümlə həmişə erkən dayanır.")
    assert len(always_short.calls) == 8  # not cached: the next call tries again
    assert len(list((cb["tmp"] / "chunks").glob("*/*.pcm"))) == 1


def test_whole_document_joins_chunks_with_punctuation_pauses(cb) -> None:
    ssml = server.build_ssml("Çatdırılma pulsuzdur. Sifarişi indi rəsmiləşdirək?", "DEFAULT", 0)
    out = server._chatterbox_tts(ssml)
    texts = [c[0] for c in cb["engine"].calls]
    assert texts == ["çatdırılma pulsuzdur. sifarişi indi rəsmiləşdirək?"]  # packed: one intonation for a clip
    long_ssml = server.build_ssml(" ".join(f"söz{i}" for i in range(20)) + ".", "DEFAULT", 0)
    out = server._chatterbox_tts(long_ssml)
    a, b = (int(0.065 * len(t) * SR) for t, *_ in cb["engine"].calls[1:])
    assert abs(len(out) // 2 - (a + b + int(0.040 * SR))) <= 2 * SR // 100  # 40 ms mid-clause joint, edges trimmed


def test_postprocess_lead_in_and_fade_in() -> None:
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR) * 32767).astype(np.int16).tobytes()
    plain = np.frombuffer(server.postprocess_pcm(tone, "DEFAULT", "Salam.", final=True), dtype=np.int16)
    led = np.frombuffer(server.postprocess_pcm(tone, "DEFAULT", "Salam.", final=True, fade_in_ms=15, lead_ms=150),
                        dtype=np.int16)
    lead = int(0.150 * SR)
    assert len(led) == len(plain) + lead and not led[:lead].any()
    peak = np.abs(led[lead:]).max()
    assert np.abs(led[lead:lead + int(0.005 * SR)]).max() < 0.4 * peak  # still ramping after 5 ms
    assert np.abs(plain[int(0.005 * SR):int(0.010 * SR)]).max() > 0.7 * peak  # the default 5 ms fade is done
    paused = np.frombuffer(server.postprocess_pcm(tone, "CLAUSE", "gecikmə olsa", pause_ms=40), dtype=np.int16)
    assert len(paused) == len(plain) + int(0.040 * SR)


# ---------------------------------------------------------------------------------------------- reply pipeline
class FakeSocket:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.frames: list[tuple[float, int, int, int, np.ndarray]] = []  # (t, gen, seq, flags, pcm)

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))

    async def send_bytes(self, data: bytes) -> None:
        gen, seq, _kind, flags = struct.unpack("<IHBB", data[:8])
        self.frames.append((time.perf_counter(), gen, seq, flags, np.frombuffer(data[8:], dtype=np.int16)))


def stream_of(text: str, token_s: float = 0.0):
    def fake_stream(history, stop, prelude=None, holder=None):
        for word in text.split(" "):
            if token_s:
                time.sleep(token_s)
            yield word + " "
        yield ("__finish__", "stop")
    return fake_stream


def test_reply_streams_chunks_with_lead_in_on_the_first_only(cb, monkeypatch) -> None:
    engine = FakeEngine(delay=0.08)
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "llm_stream", stream_of(REPLY))
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)
    monkeypatch.setattr(server, "CB_LEAD_MS", 150.0)

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Sifarişim nə vaxt gələcək?")
        return sock, call

    sock, call = asyncio.run(main())
    texts = [c[0] for c in engine.calls]
    assert texts == ["aydındır, sifarişinizi yoxladım.",
                     "kuryer bu gün saat altıya qədər çatdıracaq, gecikmə olsa, sizə zəng edəcəyik, narahat olmayın,",
                     "hər şey qaydasındadır."]
    frames = sock.frames
    assert [f[2] for f in frames] == [0, 1, 2]
    assert [f[3] for f in frames] == [server.F_FIRST, 0, server.F_LAST]
    assert frames[0][0] < engine.calls[-1][3]  # first audio left before the last chunk was synthesised
    lead = int(0.150 * SR)
    assert not frames[0][4][:lead].any() and frames[0][4][lead:lead + SR // 10].any()
    assert all(f[4][SR // 100:SR // 10].any() for f in frames[1:])  # no lead-in after the first chunk
    shown = [m["text"] for m in sock.messages if m["type"] == "agent_text"]
    first, second = REPLY.split(". ", 1)
    assert shown == [first + ".", second]  # one bubble per LLM piece, not per chunk; a 3-word opener is not held
    assert call.history[-1] == {"role": "assistant", "content": REPLY}
    assert sock.messages[-1]["type"] == "agent_done" and "error" not in sock.messages[-1]
    metric = next(m for m in sock.messages if m["type"] == "metric")
    assert metric["first_audio_ms"] < (engine.calls[-1][3] - engine.calls[0][2]) * 1000 + 400


def test_one_word_opener_joins_its_follower(cb, monkeypatch) -> None:
    engine = FakeEngine()
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "llm_stream", stream_of("Bəli. Sifarişiniz bu gün kuryerdədir."))
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Sifarişim gəlir?")
        return sock

    sock = asyncio.run(main())
    assert [c[0] for c in engine.calls] == ["bəli. sifarişiniz bu gün kuryerdədir."]
    assert [m["text"] for m in sock.messages if m["type"] == "agent_text"] == ["Bəli. Sifarişiniz bu gün kuryerdədir."]


def test_repeated_reply_comes_from_the_chunk_cache(cb, monkeypatch) -> None:
    engine = FakeEngine(delay=0.05)
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "llm_stream", stream_of("Bəli, sifarişiniz bu gün çatdırılacaq."))
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Sifarişim gələcək?")
        await call.reply("Bir də deyin, gələcək?")
        return sock

    sock = asyncio.run(main())
    assert len(engine.calls) == 1  # the second identical reply never touched the engine
    a, b = (f[4] for f in sock.frames)
    assert np.array_equal(a, b)


def test_barge_in_cancels_queued_chunks(cb, monkeypatch) -> None:
    """Barge-in while chunk 2 is on the GPU worker and chunk 3 waits behind it: chunk 2 finishes, chunk 3 never reaches
    the engine. Deterministic: chunk 2 is held inside the engine until the reply has been cancelled (it used to rely on
    a 0.3 s engine delay outlasting the cancel, which a loaded machine did not always give)."""
    release = threading.Event()
    engine = FakeEngine(hold={1: release})
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "llm_stream", stream_of(REPLY))
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)
    assert len(plan_of(REPLY)) == 3  # the scenario needs a third, queued chunk

    async def until(condition, what: str) -> None:  # the deadline only turns a broken pipeline into a failure, not a hang
        deadline = time.monotonic() + 60
        while not condition():
            assert time.monotonic() < deadline, f"timed out waiting for {what}"
            await asyncio.sleep(0.005)

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        task = asyncio.create_task(call.reply("Sifarişim nə vaxt gələcək?"))
        call.reply_task = task
        try:
            await until(lambda: sock.frames, "the first chunk's audio")
            await until(lambda: engine.started >= 2, "chunk 2 on the GPU worker")
            task.silent = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            release.set()  # chunk 2 may finish now (also on a failure above, so the worker is never left blocked)
        return sock

    asyncio.run(main())
    server.CB_POOL.submit(lambda: None).result(timeout=5)  # drain the GPU worker
    assert engine.started == 2 and len(engine.calls) == 2  # chunk 2 finished; the queued third one never ran


def test_dotless_i_first_letter_is_off_by_default(cb, monkeypatch) -> None:
    """AZCALL_CB_FIX_DOTLESS_I unset (the v4 default): chunks reach the engine unchanged, under their old cache keys."""
    monkeypatch.delenv("AZCALL_CB_FIX_DOTLESS_I", raising=False)
    s, fp = server.cb_settings(), server.cb_fingerprint()
    key = server.cb_chunk_key("ılıq hava.", 0, s, fp)
    assert server.cb_model_text("ılıq hava.") == "ılıq hava."
    server.cb_chunk_pcm("ılıq hava.")
    assert [c[0] for c in cb["engine"].calls] == ["ılıq hava."]
    assert [p.stem for p in (cb["tmp"] / "chunks").glob("*/*.pcm")] == [key]
    monkeypatch.setenv("AZCALL_CB_FIX_DOTLESS_I", "1")
    assert server.cb_chunk_key("ılıq hava.", 0, s, fp) != key  # switching the fix on never replays the old audio


def test_dotless_i_first_letter_reaches_the_engine_with_a_new_cache_key(cb, monkeypatch) -> None:
    """AZCALL_CB_FIX_DOTLESS_I=1: chatterbox's punc_norm upper-cases the first letter and its tokenizer reads "I" as "i",
    so a chunk starting with ı goes to the engine through cb_models.chatterbox_text (a leading space keeps the letter),
    under its own cache key; every other chunk keeps its key."""
    monkeypatch.setenv("AZCALL_CB_FIX_DOTLESS_I", "1")
    assert server.cb_model_text("ılıq hava.") == " ılıq hava."
    assert server.cb_model_text("ilk addım.") == "ilk addım." and server.cb_model_text("") == ""
    server.cb_chunk_pcm("ılıq hava.")
    server.cb_chunk_pcm("bəli.")
    assert [c[0] for c in cb["engine"].calls] == [" ılıq hava.", "bəli."]
    s, fp = server.cb_settings(), server.cb_fingerprint()
    # the other keys are the ones computed before the fix (no new field)
    old_style = hashlib.sha1(json.dumps({"text": "bəli.", "seed": 0, "voice": server._cb_voice(s), "fp": fp,
                                         "engine": server._cb_engine_id(s), "min_s_per_char": server.CB_MIN_S_PER_CHAR,
                                         "max_s_per_char": server.CB_MAX_S_PER_CHAR}, sort_keys=True,
                                        ensure_ascii=False).encode("utf-8")).hexdigest()
    assert server.cb_chunk_key("bəli.", 0, s, fp) == old_style
    cached = sorted(p.stem for p in (cb["tmp"] / "chunks").glob("*/*.pcm"))
    assert cached == sorted([server.cb_chunk_key("ılıq hava.", 0, s, fp), old_style])


# ---------------------------------------------------------------------------------------------- nothing to say
def test_unspeakable_chunk_never_reaches_the_engine_or_the_cache(cb, monkeypatch) -> None:
    monkeypatch.delitem(server._cb, "normalize")  # the real training-time normaliser
    for text in ("😊", "…", "—", "-", " ", "?!"):
        assert server.cb_chunk_pcm(text) == b""
    assert cb["engine"].calls == []
    assert not list((cb["tmp"] / "chunks").glob("*/*.pcm"))
    assert server._chatterbox_tts(server.build_ssml("😊", "DEFAULT", 0)) == bytes(2 * int(0.1 * SR))  # 100 ms silence


def test_plan_drops_unspeakable_chunks_and_keeps_their_pause() -> None:
    assert plan_of("😊") == []
    assert plan_of("…") == []
    ssml = server.build_ssml('Bir dəqiqə gözləyin. <break time="800ms"/> 😊', "DEFAULT", 0)
    assert server.cb_plan(ssml) == [("Bir dəqiqə gözləyin.", 800)]
    # inside a sentence an emoji just rides along (the normaliser drops it)
    assert plan_of("Sifarişiniz yoldadır, sabah çatacaq. 😊") == [("Sifarişiniz yoldadır, sabah çatacaq. 😊", None)]


def test_reply_ending_in_an_emoji_piece_speaks_no_placeholder(cb, monkeypatch) -> None:
    """Review repro: the LLM's trailing emoji / ellipsis used to reach engine.generate('') -> Chatterbox's English
    placeholder sentence in the product voice, cached for good."""
    monkeypatch.delitem(server._cb, "normalize")
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)
    monkeypatch.setattr(server, "CB_LEAD_MS", 150.0)
    for n, reply in enumerate(("Sifarişiniz yoldadır, sabah çatacaq. 😊", "Sifarişiniz yoldadır, sabah çatacaq. …",
                               "Sifarişiniz yoldadır, sabah çatacaq. —")):
        engine = FakeEngine()
        monkeypatch.setitem(server._cb, "engine", engine)
        monkeypatch.setenv("AZCALL_LIVE_CB_CACHE", str(cb["tmp"] / f"chunks{n}"))
        monkeypatch.setattr(server, "llm_stream", stream_of(reply))

        async def main():
            sock = FakeSocket()
            call = server.Call(sock, asyncio.get_running_loop())
            call.first_turn = False
            await call.reply("Sifarişim haradadır?")
            return sock

        sock = asyncio.run(main())
        assert [c[0] for c in engine.calls] == ["sifarişiniz yoldadır, sabah çatacaq."], reply
        assert all(c[0].strip() for c in engine.calls)
        audible = [f for f in sock.frames if len(f[4])]
        assert audible and audible[0][3] & server.F_FIRST and not audible[0][4][:int(0.150 * SR)].any()
        assert sock.frames[-1][3] & server.F_LAST
        assert sock.messages[-1]["type"] == "agent_done" and "error" not in sock.messages[-1]
        assert len(list((cb["tmp"] / f"chunks{n}").glob("*/*.pcm"))) == 1  # only the real sentence is cached


def test_lead_in_moves_to_the_first_audible_chunk(cb, monkeypatch) -> None:
    engine = FakeEngine()
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)
    monkeypatch.setattr(server, "CB_LEAD_MS", 150.0)
    monkeypatch.setattr(server, "llm_stream", stream_of("😊 Sifarişiniz yoldadır, sabah çatacaq."))

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        await call.reply("Sifarişim haradadır?")
        return sock

    sock = asyncio.run(main())
    audible = [f for f in sock.frames if len(f[4])]
    assert len(audible) == 1 and not audible[0][4][:int(0.150 * SR)].any() and audible[0][4][int(0.150 * SR):].any()


# ---------------------------------------------------------------------------------------------- guard, cancel, keys
def test_babble_take_is_retried_and_never_cached(cb, monkeypatch) -> None:
    text = "Sifarişiniz bu gün kuryerdədir."  # 31 chars: plausible 1.3 .. 4.7 s

    class Babbler(FakeEngine):
        def generate(self, text, **kwargs):
            if len(self.calls) == 0:
                self.calls.append((text, kwargs, 0.0, 0.0))
                return np.zeros((1, 10 * self.sr), dtype=np.float32)  # 10 s: stuck loop
            return super().generate(text, **kwargs)

    engine = Babbler()
    monkeypatch.setitem(server._cb, "engine", engine)
    pcm = server.cb_chunk_pcm(text)
    assert len(engine.calls) == 2 and len(pcm) / 2 / SR < 4.7
    assert server.cb_take_error(10 * SR, SR, 31, 0.042, 0.12) > 0
    assert server.cb_take_error(int(2.0 * SR), SR, 31, 0.042, 0.12) == 0.0
    assert server.cb_take_error(int(0.3 * SR), SR, 3, 0.042, 0.12) == 0.0  # "Hə." may be short or carry a pause
    assert server.cb_take_error(10 * SR, SR, 31, 0.042, 0.0) == 0.0  # cap off


def test_cancel_stops_the_retries_of_a_chunk(cb, monkeypatch) -> None:
    import threading

    stop = threading.Event()
    always_short = FakeEngine(short=lambda i, text: (stop.set(), True)[1])  # the barge-in lands during attempt 1
    monkeypatch.setitem(server._cb, "engine", always_short)
    pcm = server.cb_chunk_pcm("Bu cümlə həmişə erkən dayanır.", cancel=stop)
    assert len(always_short.calls) == 1 and len(pcm) == int(0.1 * SR) * 2  # the take in hand, no retries
    assert not list((cb["tmp"] / "chunks").glob("*/*.pcm"))
    assert server.cb_chunk_pcm("Başqa bir cümlə.", cancel=stop) == b""  # cancelled before it started
    assert len(always_short.calls) == 1
    seen = []
    wav, attempts, ok = server.cb_generate(lambda t, s: seen.append(s) or np.zeros(10), "x" * 50, 0, 3, 24000,
                                           cancel=stop)
    assert (seen, attempts, ok) == ([0], 1, False)


def test_barge_in_frees_the_gpu_worker_after_the_current_attempt(cb, monkeypatch) -> None:
    second = "kuryer bu gün saat altıya qədər çatdıracaq, gecikmə olsa, sizə zəng edəcəyik, narahat olmayın,"
    engine = FakeEngine(delay=0.25, short=lambda i, text: text == second)  # chunk 2 always early-stops
    monkeypatch.setitem(server._cb, "engine", engine)
    monkeypatch.setattr(server, "llm_stream", stream_of(REPLY))
    monkeypatch.setattr(server, "PACE_LEAD_S", 100.0)

    async def main():
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        task = asyncio.create_task(call.reply("Sifarişim nə vaxt gələcək?"))
        call.reply_task = task
        while not sock.frames:
            await asyncio.sleep(0.01)
        task.silent = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())
    server.CB_POOL.submit(lambda: None).result(timeout=5)
    tries = [c[0] for c in engine.calls].count(second)
    assert 1 <= tries <= 2  # without the stop event: 4 (1 + AZCALL_LIVE_CB_RETRIES)
    assert [c[0] for c in engine.calls][-1] == second  # the queued third chunk never ran


def test_sentence_split_after_a_closing_quote() -> None:
    assert server.cb_chunks("O dedi: «Sabah gəlirəm.» Sonra zəng etdi, sifarişi təsdiqlədi.") == [
        "O dedi: «Sabah gəlirəm.»", "Sonra zəng etdi, sifarişi təsdiqlədi."]
    assert server.cb_chunks('Sistemdə belə yazılıb: "Ödənilib." Başqa sualınız var?') == [
        'Sistemdə belə yazılıb: "Ödənilib."', "Başqa sualınız var?"]


def test_chunk_key_tracks_the_engine_but_clip_keys_do_not(cb, monkeypatch) -> None:
    s = server.cb_settings()
    fp = server.cb_fingerprint(s)
    base = server.cb_chunk_key("bəli.", 0, s, fp)
    ssml = server.build_ssml(speech_register(speakable("Bəli, bir saniyə.")), "ACK", "x")
    monkeypatch.setattr(server, "NATIVE_CLIPS", True)
    clip = server.clip_cache_path(ssml)
    monkeypatch.setitem(server._md5_memo, "version", "9.9.9")  # another venv / chatterbox-tts upgrade
    assert server.cb_fingerprint(s) == fp and server.clip_cache_path(ssml) == clip
    assert server.cb_chunk_key("bəli.", 0, s, fp) != base
    monkeypatch.setitem(server._md5_memo, "version", "?")  # a venv without chatterbox-tts: same clip file
    assert server.clip_cache_path(ssml) == clip
    keys = {server.cb_chunk_key("bəli.", 0, s, fp)}
    keys.add(server.cb_chunk_key("bəli.", 0, dict(s, repetition_guard="upstream" if s.get("repetition_guard") == "relaxed" else "relaxed"), fp))
    monkeypatch.setenv("AZCALL_LIVE_CB_MODEL_DIR", "/models/chatterbox-base")
    keys.add(server.cb_chunk_key("bəli.", 0, s, fp))
    assert len(keys) == 3


def test_clause_comma_option(cb, monkeypatch) -> None:
    monkeypatch.delitem(server._cb, "normalize")
    clause = "Kuryer bu gün saat altıya qədər çatdıracaq,"
    server.cb_chunk_pcm(clause)
    assert cb["engine"].calls[-1][0] == "kuryer bu gün saat altıya qədər çatdıracaq"  # product default: no comma
    default_tag = server.cb_tag()
    monkeypatch.setenv("AZCALL_LIVE_CB_CLAUSE_COMMA", "1")
    server.cb_chunk_pcm(clause)
    assert cb["engine"].calls[-1][0] == "kuryer bu gün saat altıya qədər çatdıracaq,"
    server.cb_chunk_pcm("Sifariş çatdırılıb.")
    assert cb["engine"].calls[-1][0] == "sifariş çatdırılıb."  # sentences are unchanged
    assert server.cb_tag() == default_tag + "-cc"  # clips made with it never mix with the default bank
    assert len(cb["engine"].calls) == 3  # different cache keys


def test_mms_agent_never_loads_chatterbox_for_a_missing_native_clip(cb, monkeypatch) -> None:
    monkeypatch.setattr(server, "NATIVE_CLIPS", True)
    monkeypatch.setattr(server, "LOCAL_TTS", "mms")
    server.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    kind, texts = server.CLIP_SETS["ACK_SHORT"]
    native = server.clip_cache_path(server.clip_ssml(kind, texts[0], 0))
    native.write_bytes((0.3 * np.sin(np.arange(SR // 2) / 5) * 32767).astype(np.int16).tobytes())

    def no_chatterbox(*a, **k):
        raise AssertionError("Chatterbox must not be loaded by an MMS agent")

    mms_calls = []
    monkeypatch.setattr(server, "_chatterbox_tts", no_chatterbox)
    monkeypatch.setattr(server, "tts", lambda ssml: mms_calls.append(ssml) or bytes(2 * 4800))
    monkeypatch.setattr(server, "CLIPS", {})
    server.build_clips()
    total = sum(len(t) for _, t in server.CLIP_SETS.values())
    assert sum(len(v) for v in server.CLIPS.values()) == total
    assert server.CLIPS["ACK_SHORT"][0].dur > 0.3  # the native clip that exists is played
    assert len(mms_calls) == len({server.clip_cache_path(server.clip_ssml(k, t, i), native=False)
                                  for _, (k, ts) in server.CLIP_SETS.items() for i, t in enumerate(ts)}) - 1
    assert not any(p.name.startswith("cb-") for p in server.CACHE_DIR.glob("*.pcm") if p != native)


# ---------------------------------------------------------------------------------------------- native_clips.py
class FakeSTT:
    """transcribe() -> the clip text, except that 'Ayseləm' is always heard as 'Ayselam' (the real STT does that)."""

    def __init__(self, texts: dict[bytes, str]) -> None:
        self.texts = texts

    def transcribe(self, audio, **kwargs):
        seg = type("Seg", (), {})()
        seg.text = self.texts.get(audio.tobytes()[:64], "").replace("Ayseləm", "Ayselam")
        return [seg], None


def test_native_clip_bank_is_stt_verified_and_idempotent(cb, monkeypatch, tmp_path) -> None:
    import native_clips

    takes: list[tuple[str, int]] = []
    heard: dict[bytes, str] = {}

    def fake_tts(ssml: str, seed: int = 0, use_cache: bool = True) -> bytes:
        text = next(t for _, (k, ts) in server.CLIP_SETS.items() for i, t in enumerate(ts)
                    if server.clip_ssml(k, t, i) == ssml)
        takes.append((text, seed))
        pcm = (np.random.default_rng(seed + len(text)).uniform(-0.3, 0.3, SR // 2) * 32767).astype(np.int16).tobytes()
        heard[native_clips.to16k(pcm).tobytes()[:64]] = text
        return pcm

    monkeypatch.setattr(server, "_chatterbox_tts", fake_tts)
    monkeypatch.setattr(native_clips, "load_stt", lambda *a: FakeSTT(heard))
    base = ["--only", "Ayseləm, buyurun, sizi|Bir saniyə, baxıram", "--seeds", "3", "--out", str(tmp_path / "out")]

    assert native_clips.main(base + ["--dry-run"])["synthesised"] == 0 and not takes
    first = native_clips.main(base)
    by_text = {r["text"]: r for r in first["rows"]}
    greet = by_text["Kontakt, salam! Ayseləm, buyurun, sizi dinləyirəm."]
    assert greet["status"] == "written-above-threshold" and greet["takes"] == 3 and greet["wer"] > 0.15
    assert by_text["Bir saniyə, baxıram."]["status"] == "written" and by_text["Bir saniyə, baxıram."]["wer"] == 0.0
    assert len(takes) == 4
    manifest = json.loads((server.CACHE_DIR / native_clips.MANIFEST).read_text())
    assert {e["status"] for e in manifest.values()} == {"written", "written-above-threshold"}

    second = native_clips.main(base)  # the documented command again: no GPU takes
    assert len(takes) == 4 and second["synthesised"] == 0
    assert sorted(r["status"] for r in second["rows"]) == ["cached", "cached-kept"]

    native_clips.main(base + ["--retake-kept"])
    assert len(takes) == 7  # only the greeting, 3 new takes

    (server.CACHE_DIR / native_clips.MANIFEST).unlink()  # a bank built before the manifest existed
    assert [r["status"] for r in native_clips.main(base + ["--dry-run"])["rows"] if r["wer"] > 0.15] == ["would-retake"]
    adopted = native_clips.main(base + ["--adopt"])
    assert len(takes) == 7 and sorted(r["status"] for r in adopted["rows"]) == ["adopted", "cached"]
    assert native_clips.main(base)["synthesised"] == 0


def test_word_error_rate() -> None:
    import native_clips

    assert native_clips.wer("a b c d", "a b c d") == 0.0
    assert native_clips.wer("a b c d", "a x c") == 0.5
    assert native_clips.wer("a b", "") == 1.0
    assert native_clips.wer("kontakt salam ayseləm buyurun sizi dinləyirəm",
                            "kontakt salam ayselam buyurun sizi dinləyirəm") == 1 / 6


# ---------------------------------------------------------------------------------------------- real-model benchmark
BENCH_REPLIES = [REPLY.split(", narahat")[0] + ".",
                 "Bəli, hissəli ödəniş var. 3, 6 və 12 aya bölmək olar, ilkin ödəniş tələb olunmur."]


def _words(text: str) -> str:
    import re

    return " ".join(re.sub(r"[^\w\s]", " ", server.cb_normalize(text)).split())


def bench(argv: list[str]) -> None:
    """Time-to-first-audio and RTF of the real reply pipeline (fake LLM streaming tokens, real product voice)."""
    import argparse
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--token-ms", type=float, default=25.0, help="fake LLM speed (25 ms/token ~ gpt-mini streaming)")
    ap.add_argument("--stt", action="store_true", help="read the reply audio back with our STT model (WER)")
    ap.add_argument("--guards", default="upstream",
                    help="comma list of repetition guards to bench cold (upstream,relaxed); the first one is loaded")
    ap.add_argument("--out", default=str(Path.home() / "AzCallLocal" / "liveagent" / f"bench-{time.strftime('%Y%m%d-%H%M%S')}"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    guards = [g.strip() for g in args.guards.split(",") if g.strip()]
    os.environ["AZCALL_LIVE_CB_CACHE"] = str(out / "cb-chunks")  # fresh: the first pass is cold
    os.environ["AZCALL_LIVE_CB_REPETITION_GUARD"] = guards[0]
    server.LOCAL_TTS = "chatterbox"
    synth_log: list[dict] = []
    attempts: list[int] = []
    real_chunk, real_infer = server.cb_chunk_pcm, server._cb_infer

    def timed_chunk(text: str, seed: int = 0, use_cache: bool = True, cancel=None) -> bytes:
        t0 = time.perf_counter()
        n0 = len(attempts)
        pcm = real_chunk(text, seed, use_cache, cancel)
        synth_log.append({"text": text, "synth_s": time.perf_counter() - t0, "audio_s": len(pcm) / 2 / SR,
                          "attempts": len(attempts) - n0})
        return pcm

    def counted_infer(*a, **k):
        attempts.append(1)
        return real_infer(*a, **k)

    server.cb_chunk_pcm, server._cb_infer = timed_chunk, counted_infer
    t0 = time.perf_counter()
    server._cb_load()
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    server.NATIVE_CLIPS = True
    server.warm_up()  # the server's startup path: kernel warm-up chunk (uncached) + the native clip bank
    warm_s = time.perf_counter() - t0
    clips = {name: len(v) for name, v in server.CLIPS.items()}
    print(json.dumps({"tag": server.cb_tag(), "device": server._cb.get("device"), "load_s": round(load_s, 1),
                      "warmup_and_clips_s": round(warm_s, 1), "clips": clips,
                      "clips_synthesised_now": len(synth_log) - 1}), flush=True)
    assert sum(clips.values()) == sum(len(t) for _, t in server.CLIP_SETS.values())

    async def one(text: str) -> tuple[FakeSocket, float]:
        server.llm_stream = stream_of(text, args.token_ms / 1000)
        sock = FakeSocket()
        call = server.Call(sock, asyncio.get_running_loop())
        call.first_turn = False
        t_start = time.perf_counter()
        await call.reply("bench")
        return sock, t_start

    import soundfile as sf

    rows = []
    runs = [(guards[0], "cold-1", BENCH_REPLIES[0]), (guards[0], "cold-2", BENCH_REPLIES[1]),
            (guards[0], "cached-1", BENCH_REPLIES[0])]
    runs += [(g, name, text) for g in guards[1:] for name, text in (("cold-1", BENCH_REPLIES[0]), ("cold-2", BENCH_REPLIES[1]))]
    for guard, name, text in runs:
        if os.environ["AZCALL_LIVE_CB_REPETITION_GUARD"] != guard:
            import cb_models  # on sys.path since _cb_load

            os.environ["AZCALL_LIVE_CB_REPETITION_GUARD"] = guard  # also a new chunk-cache key: cold again
            cb_models.set_repetition_guard(guard)
        label = name if len(guards) == 1 else f"{guard}-{name}"
        synth_log.clear()
        sock, t_start = asyncio.run(one(text))
        frames = sock.frames
        ttfa = (frames[0][0] - t_start) * 1000
        end = stall = 0.0
        for i, (t, *_rest, pcm) in enumerate(frames):  # client playback: gapless queue from the first frame on
            dur = len(pcm) / SR
            start = t if i == 0 else max(t, end)
            stall += max(0.0, t - end) if i else 0.0
            end = start + dur
        audio_s = sum(len(f[4]) for f in frames) / SR
        synth_s = sum(r["synth_s"] for r in synth_log)
        chunk_audio = sum(r["audio_s"] for r in synth_log)
        wav = out / f"{label}.wav"
        sf.write(wav, np.concatenate([f[4] for f in frames]), SR)
        row = {"run": label, "guard": guard, "text": text, "chunks": len(synth_log),
               "attempts": [r["attempts"] for r in synth_log], "ttfa_ms": round(ttfa),
               "heard_after_ms": round(ttfa + server.CB_LEAD_MS), "first_chunk_synth_s": round(synth_log[0]["synth_s"], 2),
               "first_chunk_audio_s": round(synth_log[0]["audio_s"], 2), "synth_s": round(synth_s, 2),
               "audio_s": round(audio_s, 2), "rtf": round(synth_s / max(chunk_audio, 1e-3), 2),
               "mid_reply_stall_s": round(stall, 2), "last_frame_s": round(frames[-1][0] - t_start, 2), "wav": str(wav)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.stt:
        import jiwer
        from faster_whisper import WhisperModel

        root = Path(__file__).resolve().parents[2]
        stt = WhisperModel(str(root / "work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16"), device="cpu",
                           compute_type="int8", cpu_threads=8)
        for row in rows:
            hyp = " ".join(seg.text for seg in stt.transcribe(row["wav"], language="az", beam_size=5)[0]).strip()
            ssml = server.build_ssml(speech_register(speakable(row["text"])), "DEFAULT", 0)
            spoken = " ".join(t for t, _ in server.cb_plan(ssml))  # digits as the voice says them
            row["wer"] = round(float(jiwer.wer(_words(spoken), _words(hyp))), 3)
            row["hyp"] = hyp
            print(json.dumps({"run": row["run"], "wer": row["wer"], "hyp": hyp}, ensure_ascii=False), flush=True)
    (out / "bench.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bench -> {out}")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench(sys.argv[1:])
    elif pytest is None:
        sys.exit("pytest is not installed in this venv: run the tests with .venv/bin/python -m pytest "
                 "tools/live-agent/test_chatterbox_path.py, or pass --bench for the real-model benchmark")
    else:
        sys.exit(pytest.main([__file__, "-q"]))
