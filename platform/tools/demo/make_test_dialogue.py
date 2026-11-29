"""Build labelled 2-voice test calls for tools/demo/eval_roles.py: operator lines in the PRODUCT voice (the running
tools/tts-server, POST /tts) and customer lines in a clearly different voice (Meta MMS Azerbaijani, CPU), laid out as a
stereo call (one voice per channel) and the mono mix of the same call.

Dialogue A: the operator answers first and greets (operator on the LEFT channel).
Dialogue B: the customer speaks first ("Alo?"), the operator's words carry fewer cues (operator on the RIGHT channel).

Usage (tts-server on :8000): work/venvs/local-ai/bin/python tools/demo/make_test_dialogue.py ~/AzCallLocal/demo/testdata
Writes <out>/dialog-{a,b}.{stereo,mono}.wav (16 kHz) + dialog-{a,b}.json labels.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

SR = 16000
DIALOGUES = {
    "a": ("left", [
        ("operator", "Kontakt.az, salam, mən Ayseləm. Sizə necə kömək edə bilərəm?"),
        ("customer", "Salam, iki gün əvvəl telefon sifariş etmişdim, hələ də gəlməyib."),
        ("operator", "Aydındır, sifariş nömrənizi deyə bilərsiniz?"),
        ("customer", "Bəli, nömrə dörd, beş, yeddi, iki, bir."),
        ("operator", "Təşəkkür edirəm. Sifarişiniz bu gün kuryerdədir, axşama qədər çatacaq."),
        ("customer", "Yaxşı, bəs hissəli ödəniş də mümkündür?"),
        ("operator", "Bəli, üç, altı və on iki aya hissəli ödəniş var."),
        ("customer", "Çox sağ olun, hələlik."),
    ]),
    "b": ("right", [
        ("customer", "Alo? Alo, eşidirsiniz məni?"),
        ("operator", "Bəli, eşidirəm, xahiş edirəm."),
        ("customer", "Dünən aldığım soyuducu səs salır, nə edim?"),
        ("operator", "Narahat olmayın, ustamız sabah gəlib baxacaq."),
        ("customer", "Saat neçədə gələ bilər?"),
        ("operator", "Səhər ondan on ikiyə qədər, sizə uyğundur?"),
        ("customer", "Hə, uyğundur, təşəkkürlər."),
    ]),
}


def product_voice(text: str, url: str = "http://127.0.0.1:8000") -> np.ndarray:
    req = urllib.request.Request(url + "/tts", data=json.dumps({"text": text, "lead_ms": 0}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    data = urllib.request.urlopen(req, timeout=600).read()
    with wave.open(io.BytesIO(data)) as w:
        sr, pcm = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return np.interp(np.linspace(0, len(pcm) - 1, int(len(pcm) * SR / sr)), np.arange(len(pcm)), pcm).astype(np.float32)


_mms: dict = {}


def mms_voice(text: str) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer, VitsModel

    if not _mms:
        name = "facebook/mms-tts-azj-script_latin"
        _mms["tok"], _mms["model"] = AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval()
    torch.manual_seed(0)
    with torch.inference_mode():
        y = _mms["model"](**_mms["tok"](text, return_tensors="pt")).waveform[0].numpy()
    sr = _mms["model"].config.sampling_rate
    return np.interp(np.linspace(0, len(y) - 1, int(len(y) * SR / sr)), np.arange(len(y)), y).astype(np.float32) * 0.8


def write(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main() -> None:
    out = Path(sys.argv[1]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, (op_side, lines) in DIALOGUES.items():
        clips = [(role, text, product_voice(text) if role == "operator" else mms_voice(text)) for role, text in lines]
        total = int(SR * (0.5 + sum(len(c) / SR + 0.45 for _, _, c in clips)))
        stereo = np.zeros((total, 2), dtype=np.float32)
        labels, t = [], 0.5
        for role, text, clip in clips:
            ch = (0 if op_side == "left" else 1) if role == "operator" else (1 if op_side == "left" else 0)
            a = int(t * SR)
            stereo[a:a + len(clip), ch] += clip
            labels.append({"start": round(t, 2), "role": role, "text": text})
            t += len(clip) / SR + 0.45
        write(out / f"dialog-{name}.stereo.wav", stereo)
        write(out / f"dialog-{name}.mono.wav", stereo.sum(axis=1))
        (out / f"dialog-{name}.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, f"{total / SR:.1f}s", len(labels), "utterances")


if __name__ == "__main__":
    main()
