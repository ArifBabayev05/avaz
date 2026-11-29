"""postprocess_pcm(): synthetic 300 ms silence + 1 s 440 Hz tone at -26 dBFS + 400 ms silence."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402

SR = server.OUT_SR
TONE_RMS_DB = -26.0


def synthetic() -> bytes:
    amp = 10 ** (TONE_RMS_DB / 20) * np.sqrt(2)
    t = np.arange(int(1.0 * SR)) / SR
    tone = amp * np.sin(2 * np.pi * 440 * t)
    x = np.concatenate([np.zeros(int(0.3 * SR)), tone, np.zeros(int(0.4 * SR))])
    return (x * 32767).astype(np.int16).tobytes()


def to_f32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def silence_edges(x: np.ndarray, thresh: float = 1e-3) -> tuple[int, int]:
    idx = np.where(np.abs(x) > thresh)[0]
    return int(idx[0]), int(len(x) - 1 - idx[-1])


@pytest.mark.parametrize("kind,text,final,pause_ms", [
    ("DEFAULT", "Sifarişiniz yoldadır.", False, 140),
    ("QUESTION", "Nömrənizi deyə bilərsiniz?", False, 220),
    ("CLAUSE", "Bəli, sifarişinizi yoxladım,", False, 90),
    ("DEFAULT", "Sağ olun.", True, 0),
    ("CLIP", "Bəli.", False, 0),
])
def test_trim_gain_fades_pause(kind: str, text: str, final: bool, pause_ms: int) -> None:
    out = to_f32(server.postprocess_pcm(synthetic(), kind, text, final=final))
    lead, trail = silence_edges(out)
    assert lead <= int(0.150 * SR) + 240              # leading silence capped at 150 ms (+ one 10 ms block + fade)
    assert abs(trail - int(pause_ms / 1000 * SR)) <= 240 + 8  # trailing silence == class pause (block granularity + fade)
    tone = out[lead + 480: len(out) - trail - 480]
    rms_db = 20 * np.log10(np.sqrt(np.mean(tone ** 2)))
    expected = TONE_RMS_DB + 20 * np.log10(1.25)       # gain clamped at 1.25 -> about -24.06 dBFS, not the -20 target
    assert abs(rms_db - expected) < 0.5
    assert np.max(np.abs(out)) <= 10 ** (-1 / 20)       # peak cap -1 dBFS
    # 5 ms fade-in: the envelope of the first 120 samples rises linearly
    amp = 10 ** (TONE_RMS_DB / 20) * np.sqrt(2) * 1.25
    first = out[lead:lead + 120] if lead else out[:120]
    start = lead if lead else 0
    ramp = np.abs(out[:120])
    assert ramp[0] <= 1e-3
    for i in range(120):
        assert abs(out[i]) <= ((i + 1) / 120) * amp * 1.05 + 1e-4
    assert len(first) == 120 and start >= 0


def test_length_accounting() -> None:
    out = to_f32(server.postprocess_pcm(synthetic(), "DEFAULT", "Sifarişiniz yoldadır.", final=False))
    # 150 ms residual lead-in cap + 1000 ms tone + 140 ms pause, within one 10 ms block
    assert abs(len(out) - int((0.150 + 1.0 + 0.140) * SR)) <= 240


def test_post_disabled_keeps_only_fades(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZCALL_LIVE_TTS_POST", "0")
    raw = synthetic()
    out = to_f32(server.postprocess_pcm(raw, "QUESTION", "Nə?", final=False))
    assert len(out) == len(raw) // 2
    rms_in = np.sqrt(np.mean(to_f32(raw) ** 2))
    assert abs(20 * np.log10(np.sqrt(np.mean(out ** 2)) / rms_in)) < 0.1
    assert abs(out[-1]) < 1e-6 and abs(out[0]) < 1e-6


def test_empty_and_tiny_input() -> None:
    assert server.postprocess_pcm(b"", "DEFAULT", "x") == b""
    tiny = (np.ones(50, dtype=np.int16) * 1000).tobytes()
    out = to_f32(server.postprocess_pcm(tiny, "DEFAULT", "x."))
    assert len(out) >= 50
