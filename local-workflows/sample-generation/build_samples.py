"""Showcase audio for the Avaz website (~/AzCallLocal/avaz-site/public/samples): AAC .m4a files + samples.json.

- scenarios: verified Avaz-5 takes made on the home PC today (work/ab/voices-20261017/avaz5-hybrid-v = male,
  avaz5-female2-v = female); lines naming a real company ("Kontakt") are left out.
- humanOrAi: 4 of the owner's own consented recordings (owner-voice-v1) and Avaz (male, arif-hybrid) saying the same
  texts, synthesised now by the Mac tts-server; all game clips are brought to 16 kHz so bandwidth does not give it away.
- call: a synthetic bank call (operator = Avaz female, customer = Avaz male) at 8 kHz telephone quality, with its turns.
Usage: python3 build_samples.py   (the Mac tts-server must answer on 127.0.0.1:8000 with voices arif-hybrid, female2)
"""
import json
import subprocess
import urllib.request
import wave
from pathlib import Path

import numpy as np

REPO = Path.home() / "Desktop/Projects/AzCall"
AB = REPO / "work/ab/voices-20261017"
OUT = Path.home() / "AzCallLocal/avaz-site/public/samples"
TMP = Path.home() / "AzCallLocal/avaz-samples/tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
TEXTS = json.loads((REPO / "work/ab/systems.json").read_text())["texts"]


def read_wav(p):
    with wave.open(str(p)) as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(n), dtype="<i2" if sw == 2 else "<i4").astype(np.float32)
        x /= 32768.0 if sw == 2 else 2147483648.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


def write_wav(p, x, sr):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def resample(x, sr, to):
    if sr == to:
        return x
    n = int(round(len(x) * to / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def lowpass(x, sr, cutoff):
    """Brick-wall FFT low-pass (before downsampling: no aliasing)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[f > cutoff] = 0
    return np.fft.irfft(X, len(x)).astype(np.float32)


def normalize(x, peak=0.89):
    m = float(np.max(np.abs(x))) or 1.0
    return x * (peak / m)


def to_m4a(x, sr, name, kbps=64):
    dur = round(len(x) / sr, 2)
    if sr < 24000:  # AAC wants >= 24 kHz at these bitrates; the content stays band-limited (16 kHz / 8 kHz phone sound)
        x, sr = resample(x, sr, 24000), 24000
    wav = TMP / (Path(name).stem + ".wav")
    write_wav(wav, normalize(x), sr)
    out = OUT / name
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(kbps * 1000), str(wav), str(out)], check=True)
    return f"/samples/{name}", dur


def tts(text, voice, seed=0):
    body = json.dumps({"text": text, "voice": voice, "seed": seed}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/tts", body, {"content-type": "application/json"})
    p = TMP / f"tts-{abs(hash((text, voice, seed)))}.wav"
    if not p.exists():
        p.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    return read_wav(p)


manifest = {
    "voices": [{"id": "male", "name": "Avaz · kişi", "desc": "Bakı operatoru, sakit və aydın"},
               {"id": "female", "name": "Avaz · qadın", "desc": "Mehriban, peşəkar operator səsi"}],
    "scenarios": [], "humanOrAi": [], "call": None, "facts": []}

# ---- scenarios (both voices for every line; the site's voice toggle filters)
SCEN = [
    ("bank", "Bank", ["d05", "l01", "d08", "l06"]),
    ("telecom", "Telekom", ["l04", "d04", "l03"]),
    ("ecommerce", "E-ticarət", ["d02", "d03", "t02"]),
    ("clinic", "Klinika", ["l05", "t05"]),
    ("service", "Müştəri xidməti", ["d06", "d01", "t08", "d09"]),
]
for sid, title, keys in SCEN:
    lines = []
    for k in keys:
        for voice, sysdir in (("male", "avaz5-hybrid-v"), ("female", "avaz5-female2-v")):
            src = AB / sysdir / k[0] / f"{k[1:]}.wav"
            if not src.exists():
                continue
            x, sr = read_wav(src)
            url, dur = to_m4a(x, sr, f"{sid}-{k}-{voice}.m4a")
            lines.append({"voice": voice, "text": TEXTS[k], "src": url, "duration": dur})
    manifest["scenarios"].append({"id": sid, "title": title, "lines": lines})
print("scenarios", sum(len(s["lines"]) for s in manifest["scenarios"]), "clips")

# ---- human or AI: owner's own recordings (consented, recorded for this project) vs Avaz on the same text
own = {json.loads(l)["audio"].split("/")[-1]: json.loads(l) for l in
       (REPO / "work/tts-data/owner-voice-v1/manifest.jsonl").read_text().splitlines() if l.strip()}
ranked = json.loads(Path("/private/tmp/claude-501/-Users-arif-Desktop-Projects-AzCall/c1f62a3b-26d8-4535-bcdc-c773d82485a5/scratchpad/owner_best.json").read_text())
picked = [p for p in ranked[3:] if Path(p).name in own and 3.5 <= own[Path(p).name]["duration"] <= 7.5][:4]
rounds = []
for i, p in enumerate(picked):
    row = own[Path(p).name]
    h, sr = read_wav(REPO / p)
    h = resample(h, sr, 16000)
    url_h, _ = to_m4a(h, 16000, f"hoa-h{i}.m4a")
    a, sra = tts(row["text"], "arif-hybrid", seed=i)
    a = resample(lowpass(a, sra, 7800), sra, 16000)
    url_a, _ = to_m4a(a, 16000, f"hoa-a{i}.m4a")
    rounds += [{"src": url_h, "answer": "human", "text": row["text"]}, {"src": url_a, "answer": "ai", "text": row["text"]}]
order = [0, 3, 5, 2, 4, 7, 1, 6]  # fixed shuffle: human/AI not alternating
manifest["humanOrAi"] = [rounds[i] for i in order if i < len(rounds)]
print("humanOrAi", len(manifest["humanOrAi"]))

# ---- synthetic 8 kHz bank call
CALL = [
    ("operator", "female2", "Salam, müştəri xidmətinə xoş gəlmisiniz, mən Leylayam. Sizə necə kömək edə bilərəm?"),
    ("customer", "arif-hybrid", "Salam, kartımı itirmişəm, onu təcili bloklamaq istəyirəm."),
    ("operator", "female2", "Narahat olmayın, indi birlikdə bloklayacağıq. Zəhmət olmasa, adınızı və doğum tarixinizi deyin."),
    ("customer", "arif-hybrid", "Rəşad Məmmədov, on iki mart, min doqquz yüz səksən səkkiz."),
    ("operator", "female2", "Təşəkkür edirəm, Rəşad bəy. Kartınız artıq bloklandı. Yeni kart üç iş günü ərzində hazır olacaq."),
    ("customer", "arif-hybrid", "Çox sağ olun. Yeni kartı hansı filialdan götürə bilərəm?"),
    ("operator", "female2", "İstədiyiniz filialdan götürə bilərsiniz, kart hazır olanda sizə mesaj gələcək. Başqa sualınız varmı?"),
    ("customer", "arif-hybrid", "Yox, hər şey aydındır, sağ olun."),
    ("operator", "female2", "Bizə zəng etdiyiniz üçün təşəkkür edirik, xoş gün arzulayıram!"),
]
SR8 = 8000
parts, turns, t = [], [], 0.25
parts.append(np.zeros(int(0.25 * SR8), np.float32))
for i, (role, voice, text) in enumerate(CALL):
    x, sr = tts(text, voice, seed=10 + i)
    x = resample(lowpass(x, sr, 3400), sr, SR8)
    x = normalize(x, 0.7 if role == "operator" else 0.6)  # two phone legs, slightly different levels
    turns.append({"start": round(t, 2), "end": round(t + len(x) / SR8, 2), "role": role, "text": text})
    parts.append(x)
    gap = 0.45 + 0.25 * (i % 3) / 2
    parts.append(np.zeros(int(gap * SR8), np.float32))
    t += len(x) / SR8 + gap
call = np.concatenate(parts)
call += np.random.default_rng(0).normal(0, 0.0025, len(call)).astype(np.float32)  # faint line noise
url, dur = to_m4a(call, SR8, "call-8k.m4a", kbps=48)
manifest["call"] = {"src": url, "duration": dur, "note": "Avaz səsləri ilə sintez edilmiş nümunə zəng, 8 kHz telefon keyfiyyəti",
                    "turns": turns, "analysis": None}
(TMP / "call_turns.json").write_text(json.dumps(turns, ensure_ascii=False, indent=1))
print("call", dur, "s,", len(turns), "turns")

manifest["facts"] = [
    {"value": "270+", "label": "saat real Azərbaycan danışığı ilə öyrədilib"},
    {"value": "2", "label": "səs: kişi və qadın"},
    {"value": "8 kHz", "label": "telefon zənglərini tanıyır, operatoru müştəridən ayırır"},
    {"value": "~3 san", "label": "canlı agentin ilk cavabı"},
]
(OUT / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("written", OUT / "samples.json")
