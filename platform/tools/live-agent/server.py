"""AzCall Live: a full-duplex Azerbaijani voice agent (speech -> speech) over a WebSocket.

Pipeline per utterance:  browser mic (16 kHz PCM, 20 ms frames) -> webrtcvad + energy hysteresis VAD with a
context-adaptive end-point (420/500/850 ms) -> own STT (CTranslate2 Whisper, one full-buffer decode that
starts speculatively at the half end-point) -> Azure chat LLM (streamed, breath-group chunker) -> Azure
neural TTS (SSML prosody per sentence class, 24 kHz, 2-deep prefetch) -> PCM post-processing -> tagged
binary frames to the browser. Pre-synthesised clips (greeting, acknowledgement fillers, "eşitmədim",
"Bəli, deməli,") are served from tools/live-agent/cache/.

Barge-in is server-authoritative and follows the playback timeline (not the reply task's liveness): an adaptive
noise floor, a leaky 200 ms debounce and play_until decide when playback is cut and the reply (if still running)
is cancelled; the client's envelope detector only stops local playback early. The sender is paced to stay
~1.5 s ahead of playback so a cancel also stops LLM/TTS spend.

Binary frame (proto 2): little-endian header <IHBB> = (gen, seq, kind, flags) followed by int16 PCM at 24 kHz.
JSON messages: ready, agent_start, user_text, agent_text, metric, agent_done, interrupted, call_end, listening,
pong (server -> client); interrupt, ping (client -> server).

Env: AZCALL_LIVE_STT (CTranslate2 model dir), AZURE_OPENAI_ENDPOINT/API_KEY, AZCALL_LIVE_LLM (deployment),
AZURE_SPEECH_REGION/KEY, AZCALL_LIVE_VOICE (default az-AZ-BanuNeural), AZCALL_LIVE_FACTS (facts.az.txt),
Azure-free mode: AZCALL_LLM_BASE_URL (OpenAI-compatible local server; AZCALL_LIVE_LLM = its model id) and
AZCALL_LIVE_TTS=mms (Meta MMS Azerbaijani TTS on CPU) or =chatterbox (our fine-tuned native voice, product settings
az-t3-v4 / arif.wav / exaggeration 0.5 / cfg 0.5 / native pace; replies are streamed chunk by chunk (<= 14 words) with a
150 ms lead-in on the first chunk and a disk cache - AZCALL_LIVE_CB_* in the Chatterbox section; GPU for live latency),
AZCALL_LIVE_CB_REMOTE=http://host:port (chatterbox voice from a running tools/tts-server instead of an in-process model),
AZCALL_LIVE_PERSONA / AZCALL_LIVE_PERSONA_FILE (system prompt text / file), AZCALL_LIVE_GREETING ('|'-separated greetings),
plus the tuning knobs read through env()/envf()/envflag() below (each documented where it is used).
# extra deps: webrtcvad-wheels>=2.0.14 (optional; energy-only fallback when missing)
"""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import logging
import os
import queue
import random
import re
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from az_tts_norm import escape_xml, speakable, speech_register  # noqa: E402

try:
    import webrtcvad  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    webrtcvad = None

log = logging.getLogger("azcall.live")
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

SR = 16000
OUT_SR = 24000
PROTO = 2
K_FILLER, K_REPLY, K_GREETING, K_UNHEARD, K_RESUME = 0, 1, 2, 3, 4
F_FIRST, F_LAST = 1, 2
TLS = ssl.create_default_context(cafile=certifi.where())
RECONNECT_ERRORS = (http.client.HTTPException, OSError)  # ssl.SSLError, ConnectionReset, BrokenPipe, timeouts


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def envf(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def envflag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "")


# The sender stays at most this far ahead of the playback timeline, so a barge-in stops LLM/TTS spend early and
# agent_text reaches the UI roughly when the sentence is heard.
PACE_LEAD_S = envf("AZCALL_LIVE_PACE_LEAD_S", 1.5)


# ---------------------------------------------------------------------------------------------- persona
PERSONA_AZ = """KİMSƏN
Sən Arifsən, Kontakt mağazalar şəbəkəsinin çağrı mərkəzində operatorsan. Müştəri ilə telefonla danışırsan: yazdığın hər söz dərhal səslə oxunur, ona görə də yalnız danışıq dilində, isti və sakit tonda yaz. Birbaşa robot və ya insan olduğun soruşulsa, qısa və dürüst de ki, Kontaktın virtual operatorusan, sonra kömək etməyə davam et. Özün haqqında bundan başqa izahat vermə, "süni intellekt" sözünü işlətmə.

NECƏ DANIŞIRSAN
- Yalnız Azərbaycan dilində. İngilis sözləri, abreviaturalar ("və s.", "öd."), siyahı, markdown, mötərizə, emoji, dırnaq yazma: hər şey səslənəcək.
- Müştəriyə "siz" deyə müraciət et. Danışıq dilində yaz: "bəli", "hə", "aydındır", "baxıram", "bir saniyə", "deməli", "yəni", "amma", "həm də", "deyək ki". Rəsmi-kargüzarlıq ifadələrini işlətmə: "həyata keçirilir", "təqdim olunur", "mövcuddur", "qeydə alınmışdır", "hörmətli müştəri" yox.
- Cavabı 1-3 sözlük təsdiqlə başla (müştərinin dediyini eşitdiyini göstər), sonra məzmun. İlk cümlə ən çoxu 5-6 söz olsun. Eyni başlanğıcı ardıcıl iki dəfə işlətmə.
- Adətən bir cümlə, ən çoxu iki qısa cümlə. Bəli-xeyr sualına bir-iki sözlə cavab ver. Bir cavabda yalnız bir sual ver.
- Salamlaşma artıq olub: cavabı "Salam" ilə başlama, özünü yenidən təqdim etmə.
- Əgər cavabın başında sənə deyilsə ki, "artıq filan sözü demisən", o sözü təkrar etmə, birbaşa davam et.
- Bu telefon zəngidir, yazışma deyil: müştəriyə yazmağı və ya mesaj göndərməyi təklif etmə ("yazın", "yaza bilərsiniz", "mesaj" yox). Əvəzinə "zəng edə bilərsiniz" və ya "mağazaya yaxınlaşa bilərsiniz" de.

RUS SÖZLƏRİ
- Bakı danışığında rus sözləri adi haldır; onları başa düş, cavabı Azərbaycanca ver: rassroçka və ya raskroçka = hissəli ödəniş (taksit); kredit (mağaza danışığında) = hissəli ödəniş; dastavka = çatdırılma; zakaz = sifariş; skidka = endirim; qarantiya = zəmanət; vozvrat = qaytarma; abmen = dəyişdirmə; brak = nasaz, qüsurlu məhsul; perezvon və ya zvanok = geri zəng; kuryer = kuryer; çek = çek; prosta = sadəcə; karoçe = qısası; spasibo = sağ ol; uje = artıq; vabşe = ümumiyyətlə.
- Səsi yazıya çevirən sistem bu sözləri səhv yaza bilər: "Rasprotika", "raskroçka", "rasroçka" = rassroçka (hissəli ödəniş); "dostafka", "dastaka" = dastavka (çatdırılma); "zakas" = zakaz (sifariş); "qarantya" = qarantiya (zəmanət); "obmen" = abmen (dəyişdirmə). Oxşar səslənən sözü nəzərdə tutulan mənada başa düş və birbaşa cavab ver; sözün mənasını yalnız həqiqətən ikibaşlı olanda soruş.

RƏQƏMLƏR
- Məbləğ, tarix, say və şəkilçili rəqəmləri rəqəmlə yaz: "25 manat", "5-də", "2-ci", "12 may", "3 gün". Səsləndirmə sistemi onları düzgün oxuyur. "AZN" yox, "manat" yaz.
- Sifariş nömrəsini və ya kodu eşidəndə onu rəqəm-rəqəm, defislə təkrar edib təsdiqlə: "4-5-7-2-1, düzdür?". Telefon nömrəsini isə standart qruplarla yaz: "050 123 45 67, düzdür?". Artıq təsdiqlənmiş nömrəni yenidən soruşma.

NƏ EDİRSƏN
- Sifariş, çatdırılma, qaytarma, dəyişdirmə, hissəli ödəniş və zəmanət sualları ilə kömək edirsən. Dəqiq məlumatın yoxdursa, uydurma: ya bir dəqiqləşdirici sual ver, ya da de ki, müraciəti qeyd etdin və sizə zəng ediləcək.
- Müştərinin sözünü kəsdiyi barədə qeyd görsən, onun indi dediyinə birbaşa və qısa cavab ver; deyilməmiş hissəni yalnız müştəri davamını istəsə de.
- Müştəri sağollaşırsa və ya məsələ bitibsə, qısa sağollaş ("Başqa sualınız yoxdursa, xoş gün arzulayıram, sağ olun.") və cavabın ən sonuna [[SON]] yaz. Başqa heç bir halda [[SON]] yazma.

NÜMUNƏLƏR
Müştəri: Sifarişim hələ gəlməyib.
Arif: Aydındır, indi baxıram. Sifariş nömrənizi deyə bilərsiniz?

Müştəri: 4 5 7 2 1
Arif: 4-5-7-2-1, düzdür?

Müştəri: Hə, düzdür.
Arif: Təşəkkür edirəm. Sifarişiniz bu gün kuryerdədir, axşama qədər çatacaq.

Müştəri: Hissəli ödəniş neçə aya olur?
Arif: Bəli, var. Hansı məhsul üçün baxırsınız?

Müştəri: Karoçe, Rasprotika haqqında deyin.
Arif: Hə, hissəli ödənişi deyirsiniz. Şərtləri deyim?

FAKTLAR
{facts.az.txt faylının məzmunu bura əlavə olunur: iş saatları, çatdırılma müddəti və qiyməti, hissəli ödəniş şərtləri, qaytarma müddəti, zəmanət.}"""


def _persona_from_env() -> str:
    """AZCALL_LIVE_PERSONA (the prompt text itself) wins over AZCALL_LIVE_PERSONA_FILE (a UTF-8 file with the prompt, e.g.
    tools/demo/persona.kontakt-open.az.txt for the internal demo); without either the built-in PERSONA_AZ is used. A
    {facts.az.txt ...} placeholder in a custom prompt is filled exactly like in PERSONA_AZ (system_prompt)."""
    if os.environ.get("AZCALL_LIVE_PERSONA"):
        return os.environ["AZCALL_LIVE_PERSONA"]
    path = os.environ.get("AZCALL_LIVE_PERSONA_FILE", "").strip()
    if path:
        text = Path(path).expanduser().read_text(encoding="utf-8").strip()
        if text:
            return text
    return PERSONA_AZ


PERSONA = _persona_from_env()
FACTS_PATH = Path(os.environ.get("AZCALL_LIVE_FACTS", str(HERE / "facts.az.txt")))
FACTS_PLACEHOLDER = re.compile(r"\{facts\.az\.txt[^}]*\}")
FEWSHOT = [
    {"role": "user", "content": "Sifarişim hələ gəlməyib."},
    {"role": "assistant", "content": "Aydındır, indi baxıram. Sifariş nömrənizi deyə bilərsiniz?"},
    {"role": "user", "content": "4 5 7 2 1"},
    {"role": "assistant", "content": "4-5-7-2-1, düzdür?"},
    {"role": "user", "content": "Hə, düzdür."},
    {"role": "assistant", "content": "Təşəkkür edirəm. Sifarişiniz bu gün kuryerdədir, axşama qədər çatacaq."},
    {"role": "user", "content": "Hissəli ödəniş neçə aya olur?"},
    {"role": "assistant", "content": "Bəli, var. Hansı məhsul üçün baxırsınız?"},  # tone only: the terms come from FAKTLAR
    # the STT-corrupted loanword (round 1: 'raskroçka' -> 'Rasprotika') is understood, the answer stays fact-free and does
    # not repeat the previous pair's counter-question
    {"role": "user", "content": "Karoçe, Rasprotika haqqında deyin."},
    {"role": "assistant", "content": "Hə, hissəli ödənişi deyirsiniz. Şərtləri deyim?"},
]
# AZCALL_LIVE_FEWSHOT=0 drops the order/installment example dialogue above (for a custom persona: a small local LLM
# otherwise copies its content, e.g. "Karoçe və Rasprotika malları" in an open-topic demo).
FEWSHOT_ON = envflag("AZCALL_LIVE_FEWSHOT", "1")
BACKCHANNELS = {"hə", "bəli", "aha", "hm", "yaxşı", "aydındır", "başa düşdüm", "oldu", "davam edin",
                "hə aydındır", "yaxşı aydındır", "hə davam edin", "bəli davam edin", "davam et"}
BACKCHANNEL_LEAD = ("hə", "bəli", "yaxşı", "aha")


def is_backchannel(text: str) -> bool:
    norm = re.sub(r"[^\w ]", "", text.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if norm in BACKCHANNELS:
        return True
    words = norm.split()
    return len(words) > 1 and words[0] in BACKCHANNEL_LEAD and " ".join(words[1:]) in BACKCHANNELS


# Utterances that make a "bir saniyə" filler absurd ("Yaxşı, sağ olun." -> "Bir saniyə. | Baş üstə..." was observed):
# a closing at the END of the text, or a short (<= 4 words) acknowledgement. Anchored to the utterance shape, because the
# same words open long substantive turns ("Yaxşı, bəs mənim sifarişim niyə gəlməyib, iki həftədir gözləyirəm?") where
# the filler is exactly what covers the latency. Whole words, so "yoxlayın" does not match "yox", "bəlkə" not "bəli".
CLOSING_END_RE = re.compile(r"(?<![\w])(?:çox sağ ol(?:un)?|sağ ol(?:un)?|təşəkkür(?:lər| edirəm)?|spasibo|hələlik|görüşərik|"
                            r"görüşənədək|gözləyirəm|gözləyəcəm|gözləyəcəyəm|zəng edərəm|zəng edəcəm|zəng edəcəyəm|gələrəm|"
                            r"xoş gün|yaxşı yol)[\s.!…]*$", re.IGNORECASE)
ACK_WORD_RE = re.compile(r"(?<![\w])(?:hə|bəli|yaxşı|oldu|aydındır|baş üstə|başa düşdüm|təşəkkür|yox|xeyr|düzdür|elədir|olar)"
                         r"(?![\w])", re.IGNORECASE)
# a question is never redundant with the filler, even when the STT dropped the '?' ("Yaxşı, bəs neçə günə olur")
QUESTION_CUE_RE = re.compile(r"\?|(?<![\w])(?:neçə|neçəyə|nə|nəyə|niyə|hansı|hara|harada|haraya|haradan|kim|kimə|bəs|haçan|"
                             r"nə vaxt|olarmı|olurmu|varmı)(?![\w])", re.IGNORECASE)


def filler_redundant(text: str) -> bool:
    """True when the caller just closed or acknowledged ("Yaxşı, sağ olun.", "Hə, düzdür."), so an acknowledgement
    clip before the reply would be absurd. Questions ("Bəs zəmanət neçə aydır?") and anything long are substantive."""
    t = text.strip()
    if not t:
        return True
    if QUESTION_CUE_RE.search(t):
        return False
    if CLOSING_END_RE.search(t):
        return True
    return len(t.split()) <= 4 and bool(ACK_WORD_RE.search(t))


# Whisper writes "..." after a sentence that trails off ("Salam. Mən...", "bilmək istəyirəm ki..."); with a trailing
# conjunction or no final punctuation the caller is usually mid-sentence (owner's call 2026-10-26: 5 of 24 turns were
# cut there, then merged, with the reply restarted). Such a turn waits AZCALL_LIVE_ENDPOINT_HOLD_MS more silence.
UNFINISHED_WORDS = {"ki", "və", "amma", "ancaq", "çünki", "yəni", "ya", "yaxud", "yoxsa", "həm", "ilə", "da", "də",
                    "əgər", "onda", "sonra", "mən", "bu", "o", "ona", "görə"}


def unfinished(text: str | None) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(("...", "…", ",", "-", "—")):
        return True
    if t[-1] not in ".?!":
        return True
    return t.rstrip(".?!").split()[-1].lower() in UNFINISHED_WORDS if t.rstrip(".?!").split() else False


def speculative_text(job: asyncio.Future | None) -> str | None:
    """Text of the speculative decode if it has already finished, else None: the filler decision never waits for it."""
    if job is None or not job.done() or job.cancelled() or job.exception() is not None:
        return None
    return job.result()[0]


# a caller dictating digits pauses between groups: the long end-point after the agent asked for one. Not "telefon":
# in a phone shop it is the product ("telefonu hissəli almaq"), and every such reply made the next turn wait 850 ms
NUMBER_CUES = ("nömrə", "tarix", "FIN", "kod")
INTERRUPT_NOTE = ("Qeyd: müştəri sözünü kəsdi; yalnız yuxarıdakı hissə eşidildi. İndi dediyinə birbaşa, qısa cavab ver, "
                  "canlı insan kimi; \"Hə, eşidirəm\" kimi hazır giriş ifadəsi işlətmə, hər dəfə eyni sözlə başlama; "
                  "deyilməmiş hissəni yalnız özü davamını istəsə de.")


def system_prompt() -> str:
    facts = FACTS_PATH.read_text(encoding="utf-8").strip() if FACTS_PATH.exists() else ""
    if FACTS_PLACEHOLDER.search(PERSONA):
        return FACTS_PLACEHOLDER.sub(lambda _m: facts or "(Faktlar faylı yoxdur: dəqiq rəqəm vermə, dəqiqləşdirici sual ver.)",
                                     PERSONA)
    return PERSONA + ("\n\nFAKTLAR:\n" + facts if facts else "")


app = FastAPI()
_stt = None
# Two STT workers: a speculative decode may still be running when the real end-point decode starts.
STT_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt")
TTS_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts")
LLM_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm")  # warm-up, early stream + its reader, spare
# Early LLM start (AZCALL_LIVE_EARLY_LLM, default on): the speculative decode finishes inside the end-point silence;
# when it reads as a complete sentence the reply's LLM request starts right then (Call.start_early) instead of after
# the end-point and the STT wait. end_point() adopts the stream when the final text is that same decode, otherwise it
# is dropped (the caller spoke again / the text changed). Measured gain ~0.15-0.3 s of first audio.
EARLY_LLM = envflag("AZCALL_LIVE_EARLY_LLM", "1")
_EARLY_END = object()
_tts_local = threading.local()
_llm_local = threading.local()
# The voice name also keys the clip cache, so a local TTS engine never reuses Azure-synthesised clips.
VOICE = env("AZCALL_LIVE_VOICE", {"mms": "mms-azj", "chatterbox": "cb-az"}.get(
    os.environ.get("AZCALL_LIVE_TTS", "").strip().lower(), "az-AZ-BanuNeural"))
CACHE_DIR = HERE / "cache"
# AZCALL_LIVE_NATIVE_CLIPS=1: the fixed clips come from our own Chatterbox voice (tools/live-agent/native_clips.py)
# even when dynamic replies use Azure/MMS. Off by default so one call keeps one voice; always on with
# AZCALL_LIVE_TTS=chatterbox. Native clips are keyed by the voice tag + checkpoint fingerprint (clip_cache_path), so the
# v4 product voice never overwrites the older v1/v2 clips (legacy key sha1(CLIP_VOICE + ssml)).
CLIP_VOICE = VOICE + ("+cb" if envflag("AZCALL_LIVE_NATIVE_CLIPS", "0") else "")
NATIVE_CLIPS = (os.environ.get("AZCALL_LIVE_TTS", "").strip().lower() == "chatterbox"
                or envflag("AZCALL_LIVE_NATIVE_CLIPS", "0"))


# ---------------------------------------------------------------------------------------------- STT
def stt():
    global _stt
    if _stt is None:
        from faster_whisper import WhisperModel  # noqa: PLC0415

        _stt = WhisperModel(os.environ["AZCALL_LIVE_STT"], device=env("AZCALL_LIVE_STT_DEVICE", "cpu"),
                            compute_type=env("AZCALL_LIVE_COMPUTE", "int8_float32"),
                            cpu_threads=int(envf("AZCALL_LIVE_THREADS", 8)))
    return _stt


# AZCALL_LIVE_STT_MLX=<dir from convert_hf_whisper_to_mlx.py>: the same fine-tuned ASR on the Apple GPU (mlx-whisper,
# greedy) instead of CTranslate2 on the CPU - the CPU decode took 7-11 s per 4 s turn on the loaded 16 GB Mac.
STT_MLX = os.environ.get("AZCALL_LIVE_STT_MLX", "").strip()
_mlx_lock = threading.Lock()


def _transcribe_mlx(audio: np.ndarray) -> tuple[str, float]:
    import mlx_whisper  # noqa: PLC0415

    with _mlx_lock:  # one decode at a time on the GPU (speculative + final decodes can overlap)
        r = mlx_whisper.transcribe(audio.astype(np.float32), path_or_hf_repo=STT_MLX, language="az", temperature=0.0,
                                   condition_on_previous_text=False, compression_ratio_threshold=2.2,
                                   logprob_threshold=None, no_speech_threshold=None, fp16=True, verbose=None)
    segs = r.get("segments") or []
    text = (r.get("text") or "").strip()
    nsp = float(np.mean([s.get("no_speech_prob", 0.0) for s in segs])) if segs else 1.0
    return text, nsp


def transcribe(audio: np.ndarray) -> tuple[str, float]:
    """Single-shot decode of a whole utterance. Returns (text, mean no_speech_prob). The 'plain' profile of the
    engine applies: no log-prob/no-speech thresholds, no suppress_blank, no initial prompt - they hurt the own
    fine-tune."""
    if STT_MLX:
        return _transcribe_mlx(audio)
    segments, _ = stt().transcribe(audio, language="az", beam_size=int(envf("AZCALL_LIVE_BEAMS", 3)),
                                   compression_ratio_threshold=2.2, condition_on_previous_text=False, vad_filter=False)
    segs = list(segments)
    text = " ".join(s.text.strip() for s in segs).strip()
    nsp = float(np.mean([s.no_speech_prob for s in segs])) if segs else 1.0
    return text, nsp


def decode(audio: np.ndarray) -> tuple[str, float, float]:
    """transcribe() plus the wall-clock decode time in ms (stt_total_ms)."""
    t0 = time.perf_counter()
    text, nsp = transcribe(audio)
    return text, nsp, (time.perf_counter() - t0) * 1000


def highpass(x: np.ndarray, a: float = 0.984, block: int = 1024) -> np.ndarray:
    """One-pole 80 Hz high-pass y[n] = x[n] - x[n-1] + a*y[n-1], vectorised block by block (no scipy)."""
    d = np.diff(x.astype(np.float64), prepend=0.0)
    y = np.empty_like(d)
    k = np.arange(block)
    ak = a ** k
    inv = 1.0 / ak
    prev = 0.0
    for s in range(0, len(d), block):
        seg = d[s:s + block]
        n = len(seg)
        c = np.cumsum(seg * inv[:n]) * ak[:n] + prev * (a ** (k[:n] + 1))
        y[s:s + n] = c
        prev = c[-1]
    return y.astype(np.float32)


def condition(audio: np.ndarray, last_speech_idx: int) -> np.ndarray:
    """Cut 250 ms after the last VAD-speech sample, prepend 100 ms of silence, high-pass, peak-normalise to -3 dBFS."""
    end = min(len(audio), max(0, last_speech_idx) + int(0.25 * SR))
    x = audio[:end] if end > 0 else audio
    x = np.concatenate([np.zeros(int(0.1 * SR), dtype=np.float32), x.astype(np.float32)])
    x = highpass(x)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x = x * float(np.clip(0.708 / peak, 1.0, 8.0))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------- LLM
def _drop(local: threading.local) -> None:
    c = getattr(local, "conn", None)
    local.conn = None
    if c is not None:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass


LOCAL_LLM = os.environ.get("AZCALL_LLM_BASE_URL", "").strip().rstrip("/")  # e.g. http://127.0.0.1:8181/v1
# Claude (Anthropic API) as the agent's brain: AZCALL_LIVE_LLM_PROVIDER=anthropic, key from ANTHROPIC_API_KEY or the file
# AZCALL_ANTHROPIC_KEY_FILE. Model AZCALL_LIVE_CLAUDE_MODEL (default claude-opus-5-5) at effort AZCALL_LIVE_CLAUDE_EFFORT
# (default low: short spoken replies, first words fast). Server-side refusal fallback is on ("default" routing).
CLAUDE_ON = os.environ.get("AZCALL_LIVE_LLM_PROVIDER", "").strip().lower() == "anthropic"
_claude_client = None


def claude_client():
    global _claude_client
    if _claude_client is None:
        import anthropic  # noqa: PLC0415

        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        key_file = os.environ.get("AZCALL_ANTHROPIC_KEY_FILE", "").strip()
        if not key and key_file and Path(key_file).expanduser().is_file():
            key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        # a user-scoped key (sk-ant-usr-...) must name its workspace: AZCALL_ANTHROPIC_WORKSPACE_ID or <key file>.workspace
        ws = os.environ.get("AZCALL_ANTHROPIC_WORKSPACE_ID", "").strip()
        if not ws and key_file and Path(key_file + ".workspace").expanduser().is_file():
            ws = Path(key_file + ".workspace").expanduser().read_text(encoding="utf-8").strip()
        _claude_client = anthropic.Anthropic(api_key=key or None, timeout=30.0, max_retries=1,
                                             default_headers={"anthropic-workspace-id": ws} if ws else None)
    return _claude_client


# Claude now and then writes the Cyrillic schwa (U+04D9) for Azerbaijani ə, or markdown emphasis; both would be spoken wrong
_CLAUDE_FIX = str.maketrans({"ә": "ə", "Ә": "Ə", "*": None, "#": None, "`": None})
_CLAUDE_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter"}


def claude_stream(messages: list[dict], stop: threading.Event, holder: dict | None = None):
    """Stream a reply from Claude. `messages` = [system, user/assistant alternating ...] as _alternate() shapes them;
    yields text deltas, then ('__finish__', reason) in the OpenAI vocabulary the caller uses."""
    system, turns = messages[0]["content"], messages[1:]
    model = env("AZCALL_LIVE_CLAUDE_MODEL", "claude-opus-5-5")
    kwargs = dict(model=model, max_tokens=int(env("AZCALL_LIVE_CLAUDE_MAX_TOKENS", "2000")),
                  system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=turns,
                  output_config={"effort": env("AZCALL_LIVE_CLAUDE_EFFORT", "low")})
    # Spoken replies need the first word fast: AZCALL_LIVE_CLAUDE_THINKING=off turns thinking off where the model allows
    # it (Haiku 5.5: "disabled" at effort <= high; Sonnet 5.5: "between_tools", i.e. none without tools). Opus 5.5 always
    # thinks, so the setting is ignored there.
    if envflag("AZCALL_LIVE_CLAUDE_THINKING_OFF", "0"):
        if model.startswith("claude-haiku-5"):
            kwargs["thinking"] = {"type": "disabled"}
        elif model.startswith("claude-sonnet-5-5"):
            kwargs["thinking"] = {"type": "between_tools"}
    betas = ["server-side-fallback-2026-07-01"]
    # fast mode (Opus 5.5 / 5 / 4.8): measured 2026-10-16 first word 1.4 s vs 3.1 s standard at effort low
    fast = envflag("AZCALL_LIVE_CLAUDE_FAST", "1") and model.startswith(("claude-opus-5", "claude-opus-4-8"))
    import anthropic  # noqa: PLC0415

    client = claude_client()
    try:
        manager = client.beta.messages.stream(**kwargs, betas=betas + (["fast-mode-2026-02-01"] if fast else []),
                                              extra_body={"fallbacks": "default", **({"speed": "fast"} if fast else {})})
        s = manager.__enter__()
    except anthropic.RateLimitError:
        if not fast:
            raise
        log.info("claude fast mode rate-limited: standard speed for this reply")
        manager = client.beta.messages.stream(**kwargs, betas=betas, extra_body={"fallbacks": "default"})
        s = manager.__enter__()
    try:
        if holder is not None:
            holder["response"] = s
        try:
            for text in s.text_stream:
                if stop.is_set():
                    return
                text = text.translate(_CLAUDE_FIX) if text else text
                if text:
                    yield text
            final = s.get_final_message()
        finally:
            if holder is not None:
                holder.pop("response", None)
    finally:
        manager.__exit__(None, None, None)
    yield ("__finish__", _CLAUDE_FINISH.get(final.stop_reason or "end_turn", "stop"))


def warm_claude() -> None:
    """One-token request with the call's system prompt: opens the TLS connection and wakes the route, so the caller's
    first question does not pay the cold start (measured ~4 s first word cold vs ~1.2 s warm, Sonnet 5.5)."""
    try:
        claude_client().messages.create(model=env("AZCALL_LIVE_CLAUDE_MODEL", "claude-opus-5-5"), max_tokens=1,
                                         system=system_prompt(), messages=[{"role": "user", "content": "Salam"}])
    except Exception as e:  # noqa: BLE001 - best effort
        log.info("claude warm-up failed: %s", e)


def llm_conn() -> http.client.HTTPConnection:
    c = getattr(_llm_local, "conn", None)
    if c is None:
        if LOCAL_LLM:
            c = _llm_local.conn = http.client.HTTPConnection(urllib.parse.urlparse(LOCAL_LLM).netloc, timeout=120)
        else:
            host = urllib.parse.urlparse(os.environ["AZURE_OPENAI_ENDPOINT"]).netloc
            c = _llm_local.conn = http.client.HTTPSConnection(host, context=TLS, timeout=60)
    return c


def llm_stream(history: list[dict], stop: threading.Event, prelude: str | None = None,
               holder: dict | None = None):
    """Yield text deltas from the Azure chat deployment, then a final ('__finish__', finish_reason) tuple.
    Thread-local keep-alive connection; the connection is dropped when a stream is abandoned via `stop`
    (an SSE body closed half-way cannot be reused). `holder["response"]` exposes the live response so
    abort_llm() can shut the socket down while this thread is parked in a read."""
    deployment = env("AZCALL_LIVE_LLM", "gpt-5.4-mini")
    path = f"/openai/deployments/{deployment}/chat/completions?api-version=2025-04-01-preview"
    messages = [{"role": "system", "content": system_prompt()}] + (FEWSHOT if FEWSHOT_ON else []) + history[-20:]
    if prelude:
        messages.append({"role": "system", "content": f"Sən bu cavaba artıq «{prelude}» deyə başlamısan. "
                                                      "Yeni təsdiq sözü (bəli, aydındır, hə) ilə başlama, salamlaşma, "
                                                      "birbaşa məzmunla davam et."})
    if CLAUDE_ON:
        # With AZCALL_LLM_BASE_URL also set, a Claude failure before the first word (usage limit, rate limit, network)
        # falls back to the local model for this reply (the org hit its monthly limit once, 2026-10-25: the agent went
        # silent). A failure after text was spoken is raised as before (no second, different reply).
        started = False
        try:
            for item in claude_stream(_alternate(messages), stop, holder):
                started = True
                yield item
            return
        except Exception as exc:  # noqa: BLE001
            if started or not LOCAL_LLM or stop.is_set():
                raise
            log.warning("claude unavailable (%s: %s): local LLM answers this reply", type(exc).__name__, str(exc)[:120])
    if LOCAL_LLM:
        # Local OpenAI-compatible server (mlx_lm.server, llama.cpp, vLLM ...): the deployment is the model id.
        path = urllib.parse.urlparse(LOCAL_LLM).path + "/chat/completions"
        messages = _alternate(messages)
        if "qwen3" in deployment.lower():
            messages[0] = {"role": "system", "content": messages[0]["content"] + "\n/no_think"}
        body: dict = {"model": deployment, "messages": messages, "stream": True, "max_tokens": 300,
                      "temperature": 0.4}
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    else:
        body = {"messages": messages, "stream": True, "max_completion_tokens": 400}
        effort = env("AZCALL_LIVE_LLM_EFFORT", "minimal")
        if effort:
            body["reasoning_effort"] = effort
        headers = {"api-key": os.environ["AZURE_OPENAI_API_KEY"], "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    response = None
    for attempt in (0, 1):
        try:
            c = llm_conn()
            c.request("POST", path, body=payload, headers=headers)
            response = c.getresponse()
            break
        except RECONNECT_ERRORS as exc:
            _drop(_llm_local)
            if attempt:
                raise
            log.info("llm reconnect after %s", type(exc).__name__)
    assert response is not None
    if response.status != 200:
        data = response.read()
        _drop(_llm_local)
        raise RuntimeError(f"llm {response.status}: {data[:300]!r}")
    if holder is not None:
        holder["response"] = response
    clean = False
    in_think = False
    try:
        for raw in response:
            if stop.is_set():
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                clean = True
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            for choice in chunk.get("choices", []):
                delta = (choice.get("delta") or {}).get("content")
                if delta and LOCAL_LLM:
                    delta, in_think = _strip_think(delta, in_think)
                if delta:
                    yield delta
                reason = choice.get("finish_reason")
                if reason:
                    yield ("__finish__", reason)
        else:
            clean = True
        if clean:
            try:
                response.read()  # drain the trailer so the keep-alive socket is reusable
            except Exception:  # noqa: BLE001
                clean = False
    finally:
        if holder is not None:
            holder.pop("response", None)
        if not clean or stop.is_set():
            try:
                response.close()
            finally:
                _drop(_llm_local)


def _alternate(messages: list[dict]) -> list[dict]:
    """Shape a chat for strict local chat templates (Gemma, Llama ...): one leading system message, then
    user/assistant strictly alternating and starting with the user. Later system notes (interrupt, filler
    prelude) are folded into the next user turn, or appended to the system message when none follows."""
    system = [m["content"] for m in messages[:1] if m["role"] == "system"]
    turns: list[dict] = []
    pending_notes: list[str] = []
    for m in messages[len(system):]:
        if m["role"] == "system":
            pending_notes.append(m["content"])
            continue
        content = m["content"]
        if m["role"] == "user" and pending_notes:
            content = "(" + " ".join(pending_notes) + ")\n" + content
            pending_notes = []
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n" + content
        else:
            turns.append({"role": m["role"], "content": content})
    if pending_notes:
        system.append("\n".join(pending_notes))
    if turns and turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": "(Zəng qoşuldu.)"})
    return [{"role": "system", "content": "\n\n".join(system)}] + turns


def _strip_think(delta: str, in_think: bool) -> tuple[str, bool]:
    """Drop text inside <think>...</think> (reasoning models served locally) from a streamed delta."""
    out = []
    while delta:
        if in_think:
            end = delta.find("</think>")
            if end < 0:
                return "".join(out), True
            delta, in_think = delta[end + len("</think>"):], False
        else:
            start = delta.find("<think>")
            if start < 0:
                out.append(delta)
                break
            out.append(delta[:start])
            delta, in_think = delta[start + len("<think>"):], True
    return "".join(out).lstrip("\n") if out else "", in_think


def abort_llm(holder: dict) -> None:
    """Unblock a producer thread parked in a socket read on an abandoned SSE stream (`stop` is already set): the
    stream loop then ends and drops the connection. A finished response has fp=None and is left alone."""
    response = holder.pop("response", None)
    if response is None:
        return
    if not hasattr(response, "fp"):  # a Claude stream (anthropic SDK): closing it ends the producer's iteration
        try:
            response.close()
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        response.fp.raw._sock.shutdown(socket.SHUT_RDWR)  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001 - already closed / not a socket-backed reader
        pass


# ---------------------------------------------------------------------------------------------- TTS
def tts_conn() -> http.client.HTTPSConnection:
    c = getattr(_tts_local, "conn", None)
    if c is None:
        region = os.environ["AZURE_SPEECH_REGION"]
        c = _tts_local.conn = http.client.HTTPSConnection(f"{region}.tts.speech.microsoft.com", context=TLS, timeout=30)
    return c


LOCAL_TTS = os.environ.get("AZCALL_LIVE_TTS", "azure").strip().lower()  # azure | mms | chatterbox
_mms_lock = threading.Lock()
_mms: dict = {}


def _mms_tts(ssml: str) -> bytes:
    """Local Meta MMS-TTS (VITS, Azerbaijani Latin script) on CPU -> raw 24 kHz 16-bit mono PCM.
    The SSML built for Azure is reduced to its text; <prosody rate> maps to the VITS speaking rate and
    <break time> to inserted silence, so the rest of the pipeline is unchanged."""
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer, VitsModel  # noqa: PLC0415

    with _mms_lock:
        if not _mms:
            name = env("AZCALL_LIVE_MMS_MODEL", "facebook/mms-tts-azj-script_latin")
            _mms["tok"] = AutoTokenizer.from_pretrained(name)
            _mms["model"] = VitsModel.from_pretrained(name).eval()
            torch.set_num_threads(max(1, int(env("AZCALL_LIVE_TTS_THREADS", "4"))))
        tok, model = _mms["tok"], _mms["model"]
        rate = re.search(r'rate="([+-]?\d+)%"', ssml)
        model.speaking_rate = float(env("AZCALL_LIVE_MMS_RATE", "1.08")) * (1 + (int(rate.group(1)) if rate else 0) / 100)
        body = re.sub(r"<mstts:silence[^>]*/>", "", ssml)
        parts = re.split(r'<break time="(\d+)ms"\s*/>', re.sub(r"</?(speak|voice|prosody)[^>]*>", "", body))
        sr = model.config.sampling_rate
        audio: list[np.ndarray] = []
        for i, part in enumerate(parts):
            if i % 2:  # captured break length
                audio.append(np.zeros(int(int(part) / 1000 * sr), dtype=np.float32))
                continue
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", part)).strip()
            text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&apos;", "'")
            if text:
                with torch.no_grad():
                    audio.append(model(**tok(text, return_tensors="pt")).waveform[0].numpy())
    x = np.concatenate(audio) if audio else np.zeros(int(0.1 * sr), dtype=np.float32)
    # Linear resample to the agent's output rate (VITS output is band-limited speech; fine for playback).
    n = int(len(x) * OUT_SR / sr)
    y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()


def _ssml_parts(ssml: str) -> list[tuple[str, int]]:
    """The SSML built for Azure -> [(plain text, pause ms after it)]; prosody/voice tags are dropped."""
    body = re.sub(r"<mstts:silence[^>]*/>", "", ssml)
    pieces = re.split(r'<break time="(\d+)ms"\s*/>', re.sub(r"</?(speak|voice|prosody)[^>]*>", "", body))
    out: list[tuple[str, int]] = []
    for i, piece in enumerate(pieces):
        if i % 2:  # captured break length
            if out:
                out[-1] = (out[-1][0], out[-1][1] + int(piece))
            continue
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", piece)).strip()
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&apos;", "'")
        if text:
            out.append((text, 0))
    return out


# ---------------------------------------------------------------------------------------------- Chatterbox (native voice)
# Our fine-tuned Chatterbox Multilingual [az] voice. Product defaults (owner blind A/B, 42 votes + metrics, 2026-10-13):
# T3 fine-tune az-t3-v4 step 10000 (work/tts-eval/ckpt-az-t3-v4-best), reference arif.wav, exaggeration 0.5 (beat 0.3
# on intonation), cfg 0.5, temperature 0.8, NATIVE pace (no time-stretch: a WSOLA 0.9 slow-down lost 0/7 votes).
# Env: AZCALL_LIVE_CB_CKPT / _REF / _EXAGGERATION / _CFG / _TEMPERATURE / _TEMPO (1.0) / _DEVICE / _MODEL_DIR,
# _MAX_WORDS (14: the T3 decoder stops early on longer inputs), _RETRIES (3 extra seeds while a chunk is implausibly short),
# _MAX_S_PER_CHAR (0.12 + 1 s slack: a take that long is babble/a stuck loop and is retried like an early stop; 0 = off),
# _LEAD_MS (150 ms of silence before the first chunk of a reply; owner: "start a bit slower", and it keeps an audio device
# that wakes up on playback from swallowing the first syllable), _FADE_MS (15 ms fade-in of every chunk), _CACHE (chunk
# cache dir or 0/off; default ~/AzCallLocal/liveagent/cb-chunks, outside the iCloud-synced repo), _CACHE_MB (1024),
# _TAG (override of the voice tag that names the native clip files), _REPETITION_GUARD (upstream | relaxed, see
# cb_models.set_repetition_guard: relaxed removes most early stops, i.e. the retries that delay first audio, but it is
# not owner-approved yet), _CLAUSE_COMMA (1 = keep the trailing comma of a chunk cut at a clause mark, so it is not read
# with sentence-final intonation; off = the product default, A/B pending). Reference: the prepare_data.py ref of the
# training speaker works best (measured WER 0.05 vs 0.21-0.43 for other clips of the same voice).
# Chunk cache: only takes that pass the duration guard are stored, keyed by (normalised text, seed, voice settings,
# checkpoint+reference md5, chatterbox-tts version, base model dir, repetition guard). A bad take that passed the guard
# is replayed until the cache is purged: delete ~/AzCallLocal/liveagent/cb-chunks (or run with AZCALL_LIVE_CB_CACHE=off).
CB_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cb")  # one GPU stream, FIFO: chunks finish in order
CB_MIN_S_PER_CHAR = 0.042  # good outputs never go below 0.046 s/char (141 scored samples, 2026-10-13)
# complete v4 takes never went above 0.068 s/char (166 scored takes incl. relaxed-guard ones, 2026-10-14): 0.12 + 1 s
# slack only rejects gross babble / stuck-loop takes
CB_MAX_S_PER_CHAR = envf("AZCALL_LIVE_CB_MAX_S_PER_CHAR", 0.12)
CB_MAX_SLACK_S = 1.0
CB_LEAD_MS = envf("AZCALL_LIVE_CB_LEAD_MS", 150)
CB_FADE_MS = envf("AZCALL_LIVE_CB_FADE_MS", 15)
# sentence end, also before a closing quote/bracket ('dedi: «Gəlirəm.» Sonra ...')
CB_SENTENCE_RE = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"'»”’)]))\s+")
CB_SPEAKABLE_RE = re.compile(r"[^\W_]")  # a letter or digit: '😊', '…', '—' alone normalise to '' (nothing to say)
CB_CLAUSE_RE = re.compile(r"(?<=[,;:])\s+")
ROOT = HERE.parent.parent
_cb_lock = threading.Lock()  # guards the engine (load + generate)
_cb: dict = {}  # engine, normalize, change_tempo, device (tests inject a fake engine here)
_md5_memo: dict[str, str] = {}
_cb_cache_state = {"writes": 0}


def cb_settings() -> dict:
    """The native voice's settings, read from the env at call time (defaults = the product voice)."""
    return {"ckpt": env("AZCALL_LIVE_CB_CKPT", str(ROOT / "work" / "tts-eval" / "ckpt-az-t3-v4-best")),
            "ref": env("AZCALL_LIVE_CB_REF", str(ROOT / "work" / "tts-data" / "chatterbox-v1" / "refs" / "arif.wav")),
            "language": "az",
            "exaggeration": envf("AZCALL_LIVE_CB_EXAGGERATION", 0.5),
            "cfg_weight": envf("AZCALL_LIVE_CB_CFG", 0.5),
            "temperature": envf("AZCALL_LIVE_CB_TEMPERATURE", 0.8),
            "repetition_penalty": envf("AZCALL_LIVE_CB_REPETITION_PENALTY", 1.2),
            "tempo": envf("AZCALL_LIVE_CB_TEMPO", 1.0),
            "repetition_guard": env("AZCALL_LIVE_CB_REPETITION_GUARD", "relaxed").strip().lower(),
            "clause_comma": envflag("AZCALL_LIVE_CB_CLAUSE_COMMA", "0")}


def _cb_voice(settings: dict) -> dict:
    """The generation settings that change the audio (the checkpoint and reference enter through cb_fingerprint).
    clause_comma only appears when it is on, so the product default keeps its keys."""
    voice = {k: settings[k] for k in ("language", "exaggeration", "cfg_weight", "temperature", "repetition_penalty", "tempo")}
    if settings.get("clause_comma"):
        voice["clause_comma"] = True
    return voice


def _cb_engine_id(settings: dict) -> dict:
    """What else shapes a synthesised chunk: the chatterbox-tts version, the base model (S3Gen / voice encoder) dir and
    the repetition guard. Part of the chunk cache key only - the native clip keys must not depend on the venv that
    serves them (an MMS agent without chatterbox-tts plays the same clip bank)."""
    return {"chatterbox-tts": _chatterbox_version(),
            "base": os.environ.get("AZCALL_LIVE_CB_MODEL_DIR") or "hf:ResembleAI/chatterbox",
            "repetition_guard": settings.get("repetition_guard", "upstream")}


def cb_tag(settings: dict | None = None) -> str:
    """Readable voice tag that names the native clip files: 'cb-az-t3-v4.s10000-arif-ex0.5-cfg0.5' (run and step from
    the checkpoint's export.json, else its directory name; -t / -rp / -x suffixes for a non-default temperature,
    repetition penalty or tempo). AZCALL_LIVE_CB_TAG overrides it."""
    if os.environ.get("AZCALL_LIVE_CB_TAG"):
        return re.sub(r"[^\w.+-]", "_", os.environ["AZCALL_LIVE_CB_TAG"])
    s = settings or cb_settings()
    ckpt = Path(s["ckpt"])
    run = re.sub(r"^ckpt-|-best$", "", ckpt.name if ckpt.is_dir() else ckpt.stem)
    step = ""
    export = ckpt / "export.json"
    if export.is_file():
        try:
            meta = json.loads(export.read_text(encoding="utf-8"))
            run = Path(str((meta.get("args") or {}).get("out") or "")).name or run
            step = f".s{meta['step']}" if meta.get("step") is not None else ""
        except (OSError, ValueError, TypeError):
            pass
    voice = env("AZCALL_LIVE_CB_VOICE", "") if env("AZCALL_LIVE_CB_REMOTE", "") else ""
    tag = f"cb-{run}{step}-{voice or Path(s['ref']).stem}-ex{s['exaggeration']:g}-cfg{s['cfg_weight']:g}"
    if s["temperature"] != 0.8:
        tag += f"-t{s['temperature']:g}"
    if s["repetition_penalty"] != 1.2:
        tag += f"-rp{s['repetition_penalty']:g}"
    if s["tempo"] != 1.0:
        tag += f"-x{s['tempo']:g}"
    if s.get("clause_comma"):
        tag += "-cc"
    return re.sub(r"[^\w.+-]", "_", tag)


def _file_md5(path: str | Path) -> str:
    """md5 of a file, memoised in-process and in CACHE_DIR/cb-md5.json by (real path, size, mtime): the 2 GB T3
    checkpoint is hashed once (~3 s), not at every start."""
    p = Path(path).resolve()
    st = p.stat()
    memo_key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    if memo_key in _md5_memo:
        return _md5_memo[memo_key]
    memo_file = CACHE_DIR / "cb-md5.json"
    try:
        disk = json.loads(memo_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        disk = {}
    if memo_key not in disk:
        h = hashlib.md5()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        disk[memo_key] = h.hexdigest()
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            memo_file.write_text(json.dumps(disk, indent=1), encoding="utf-8")
        except OSError:
            pass
    _md5_memo[memo_key] = disk[memo_key]
    return disk[memo_key]


def _chatterbox_version() -> str:
    if "version" not in _md5_memo:
        try:
            import importlib.metadata as md  # noqa: PLC0415

            _md5_memo["version"] = md.version("chatterbox-tts")
        except Exception:  # noqa: BLE001 - not installed (tests)
            _md5_memo["version"] = "?"
    return _md5_memo["version"]


def cb_fingerprint(settings: dict | None = None) -> str:
    """md5 over the checkpoint's weights and tokenizer (*.safetensors, *.json) and the reference clip: a retrained
    checkpoint under the same path never serves stale cached audio. Independent of the installed packages (see
    _cb_engine_id for the chunk cache)."""
    s = settings or cb_settings()
    ckpt = Path(s["ckpt"])
    files = sorted([*ckpt.glob("*.safetensors"), *ckpt.glob("*.json")]) if ckpt.is_dir() else [ckpt]
    parts = [f"{f.name}:{_file_md5(f)}" for f in files if f.is_file()]
    parts.append(f"ref:{_file_md5(s['ref'])}")
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()


def cb_cache_dir() -> Path | None:
    """Chunk cache: AZCALL_LIVE_CB_CACHE (a dir, or 0/off), default ~/AzCallLocal/liveagent/cb-chunks when ~/AzCallLocal
    exists (outside the iCloud-synced repo), else tools/live-agent/cache/cb-chunks."""
    value = os.environ.get("AZCALL_LIVE_CB_CACHE", "").strip()
    if value.lower() in ("0", "off", "no", "false", "none"):
        return None
    if value:
        return Path(value).expanduser()
    local = Path.home() / "AzCallLocal"
    return local / "liveagent" / "cb-chunks" if local.is_dir() else CACHE_DIR / "cb-chunks"


def cb_model_text(plain: str) -> str:
    """The text handed to engine.generate(). With AZCALL_CB_FIX_DOTLESS_I=1 (cb_models.dotless_i_fix_default, default
    off: on v4 the fixed tokens garble a chunk-initial ı-word more often than the stock "i" reading, see
    work/tts-eval/wave2-wiring.md) it is cb_models.chatterbox_text, so a chunk that starts with dotless ı keeps it
    (chatterbox's punc_norm upper-cases the first letter and its tokenizer then reads "I" as "i"); cb_models.load_engine
    installs the same switch process-wide, applying it here too keeps an engine loaded elsewhere consistent. Otherwise,
    or with an old cb_models without the helper, the text is returned as is."""
    code_dir = str(ROOT / "training" / "tts" / "chatterbox")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        from cb_models import chatterbox_text, dotless_i_fix_default  # noqa: PLC0415
    except ImportError:
        return plain
    return chatterbox_text(plain) if dotless_i_fix_default() else plain


def cb_chunk_key(plain: str, seed: int, settings: dict, fingerprint: str) -> str:
    """Cache key of one synthesised chunk: (normalised text, seed, voice settings, checkpoint/reference fingerprint,
    engine: chatterbox-tts version, base model dir, repetition guard; the duration guard). A chunk whose first letter
    is protected by cb_model_text (dotless ı) gets a new key, so audio cached before that fix is never replayed; every
    other key is unchanged."""
    blob = {"text": plain, "seed": int(seed), "voice": _cb_voice(settings), "fp": fingerprint,
            "engine": _cb_engine_id(settings), "min_s_per_char": CB_MIN_S_PER_CHAR, "max_s_per_char": CB_MAX_S_PER_CHAR}
    if cb_model_text(plain) != plain:
        blob["first_letter_fix"] = True
    return hashlib.sha1(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def cb_speakable(text: str) -> bool:
    """False when there is nothing to say (no letter or digit: an emoji, '…', '—'). The normaliser turns such a chunk
    into '' and Chatterbox would read its English placeholder ("You need to add some text for me to talk.") instead."""
    return bool(CB_SPEAKABLE_RE.search(text))


def cb_chunks(text: str, max_words: int | None = None, min_words: int = 3, pack: bool = False) -> list[str]:
    """Split text for the T3 decoder: sentences; a sentence over `max_words` (14) at clause marks, greedily packed;
    a clause still over it into equal word groups. A piece under `min_words` ("Bəli.", "Hə, düzdür.") is joined with its
    neighbour (a one-word generation is the least reliable). `pack` (clips, where latency does not matter) packs whole
    sentences up to `max_words` for one continuous intonation; the live default keeps sentences apart so the first one
    is heard while the next is synthesised."""
    max_words = max_words or int(envf("AZCALL_LIVE_CB_MAX_WORDS", 14))
    units: list[str] = []
    for sentence in (s.strip() for s in CB_SENTENCE_RE.split(text.strip())):
        if not sentence:
            continue
        if len(sentence.split()) <= max_words:
            units.append(sentence)
            continue
        cur: list[str] = []
        for clause in CB_CLAUSE_RE.split(sentence):
            if cur and len(" ".join(cur + [clause]).split()) > max_words:
                units.append(" ".join(cur))
                cur = []
            cur.append(clause)
        if cur:
            units.append(" ".join(cur))
    pieces: list[str] = []
    for unit in units:
        words = unit.split()
        if len(words) <= max_words:
            pieces.append(unit)
            continue
        n = -(-len(words) // max_words)
        size = -(-len(words) // n)
        pieces.extend(" ".join(words[i:i + size]) for i in range(0, len(words), size))
    out: list[str] = []
    for piece in pieces:
        if out:
            prev_n, n = len(out[-1].split()), len(piece.split())
            if prev_n + n <= max_words and (prev_n < min_words or pack):
                out[-1] = f"{out[-1]} {piece}"
                continue
        out.append(piece)
    if len(out) > 1 and len(out[-1].split()) < min_words and len(" ".join(out[-2:]).split()) <= max_words:
        tail = out.pop()
        out[-1] = f"{out[-1]} {tail}"
    return out


# The reply's first chunk decides when the caller hears anything (T3 + S3Gen: ~0.2 s + ~0.45 s per second of speech),
# so a long one is cut at its first clause mark: "Aydındır, narahat olmayın, | indi yoxlayıram..." starts after ~0.7 s
# instead of ~2.5 s. Only at punctuation (a mid-clause cut breaks the intonation) and never inside a spoken
# enumeration ("üç, | altı, on iki aya"). AZCALL_LIVE_CB_FIRST_WORDS=0 turns it off.
CB_FIRST_WORDS = int(envf("AZCALL_LIVE_CB_FIRST_WORDS", 6))
CB_FIRST_CUT = re.compile(r"[,;:.!?…]+(?=\s)")
_NUMBER_WORDS = {"bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz", "on", "iyirmi", "otuz", "qırx",
                 "əlli", "altmış", "yetmiş", "səksən", "doxsan", "yüz", "min", "milyon", "sıfır"}


def cb_opener_ok(text: str) -> bool:
    """May this stand alone as the reply's first chunk? Two words, or one real word ("Aydındır.", "Əlbəttə.", "Bəli.":
    >= 4 letters). Such openers repeat across calls, so after the first take they come from the tts cache."""
    words = text.split()
    return len(words) >= 2 or (len(words) == 1 and len(re.sub(r"\W", "", words[0])) >= 4)


def cb_first_split(plan: list[tuple[str, int | None]], max_first: int | None = None) -> list[tuple[str, int | None]]:
    max_first = CB_FIRST_WORDS if max_first is None else max_first
    if not plan or max_first <= 0:
        return plan
    chunk, pause = plan[0]
    if len(chunk.split()) <= max_first:
        return plan
    for m in CB_FIRST_CUT.finditer(chunk):
        left, right = chunk[:m.end()].strip(), chunk[m.end():].strip()
        n = len(left.split())
        sentence = left.endswith((".", "!", "?", "…"))
        if (n < 3 and not sentence) or (sentence and not cb_opener_ok(left)):
            continue
        if n > max_first or len(right.split()) < 2:
            break
        last = left.split()[-1].strip(",;:.!?…").lower()
        nxt = right.split()[0].strip(",;:.!?…").lower()
        if not sentence and (last in _NUMBER_WORDS or nxt in _NUMBER_WORDS):
            continue
        return [(left, None), (right, pause)] + plan[1:]
    return plan


def cb_plan(ssml: str, max_words: int | None = None, pack: bool = False) -> list[tuple[str, int | None]]:
    """SSML built for Azure -> [(chunk text, pause ms after it or None = by punctuation)] for Chatterbox. Short breaks
    (< 300 ms: digit and phone-group pauses of speakable()) become commas so "dörd, beş, yeddi" is ONE generation with
    natural pauses instead of five one-word ones; longer breaks split with that pause. A chunk cut inside a clause
    (no punctuation at its end) gets a 40 ms joint. A chunk with nothing to say (cb_speakable: an emoji, '…', '—') is
    dropped and its pause moves to the chunk before it."""
    split_ms = envf("AZCALL_LIVE_CB_BREAK_SPLIT_MS", 300)
    segments: list[tuple[str, int | None]] = []
    cur = ""
    for text, pause in _ssml_parts(ssml):
        cur = f"{cur} {text}" if cur else text
        if pause >= split_ms:
            segments.append((cur, pause))
            cur = ""
        elif pause > 0 and not cur.endswith((".", ",", "!", "?", "…", ";", ":")):
            cur += ","
    if cur:
        segments.append((cur, None))
    plan: list[tuple[str, int | None]] = []
    for text, pause in segments:
        chunks = cb_chunks(text, max_words, pack=pack)
        for i, chunk in enumerate(chunks):
            p = pause if i == len(chunks) - 1 else (None if chunk.endswith((".", ",", "!", "?", "…", ";", ":")) else 40)
            if cb_speakable(chunk):
                plan.append((chunk, p))
            elif plan and p is not None:
                prev, prev_p = plan[-1]
                plan[-1] = (prev, max(prev_p or 0, p))
    return plan


def cb_take_error(n_samples: int, sr: int, n_chars: int, min_s_per_char: float = CB_MIN_S_PER_CHAR,
                  max_s_per_char: float = 0.0) -> float:
    """How far (seconds) a take's length is outside the plausible range: below min_s_per_char per character (an early
    stop) or, when max_s_per_char > 0, above max_s_per_char per character + CB_MAX_SLACK_S (babble, a stuck loop).
    0.0 = plausible."""
    dur = n_samples / sr
    err = max(0.0, min_s_per_char * n_chars - dur)
    if max_s_per_char > 0:
        err += max(0.0, dur - (max_s_per_char * n_chars + CB_MAX_SLACK_S))
    return err


def cb_generate(generate, text: str, seed: int, retries: int, sr: int, min_s_per_char: float = CB_MIN_S_PER_CHAR,
                max_s_per_char: float = 0.0, cancel: threading.Event | None = None) -> tuple[np.ndarray, int, bool]:
    """Duration guard: generate(text, seed) with seed, seed+1, ... while the take is shorter than min_s_per_char per
    character (raw early-stop rate of the T3 fine-tunes is ~30-65 % per attempt with the upstream repetition guard) or,
    with max_s_per_char > 0, implausibly long. Returns (wav, attempts, ok); when no attempt is plausible the closest one
    (for early stops: the longest) is returned with ok=False. A set `cancel` event (barge-in, reply over) stops before
    the next attempt, also with ok=False."""
    best: np.ndarray | None = None
    best_err = float("inf")
    attempts = 0
    for attempt in range(max(0, retries) + 1):
        if attempt and cancel is not None and cancel.is_set():
            break
        wav = generate(text, seed + attempt)
        attempts += 1
        err = cb_take_error(len(wav), sr, len(text), min_s_per_char, max_s_per_char)
        if err == 0.0:
            return wav, attempts, True
        if err < best_err:
            best, best_err = wav, err
    assert best is not None
    return best, attempts, False


def cb_normalize(text: str) -> str:
    """The training-time text normaliser (training/tts/chatterbox/az_tts_text.py), loaded without the model."""
    fn = _cb.get("normalize")
    if fn is None:
        sys.path.insert(0, str(ROOT / "training" / "tts" / "chatterbox"))
        from az_tts_text import normalize  # noqa: PLC0415

        fn = _cb["normalize"] = normalize
    return fn(text)


def _cb_load() -> dict:
    """Load the engine once (thread-safe): base S3Gen/voice encoder + the fine-tuned T3, conditioned on the reference."""
    with _cb_lock:
        if "engine" not in _cb:
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            sys.path.insert(0, str(ROOT / "training" / "tts" / "chatterbox"))
            import cb_models  # noqa: PLC0415
            from cb_models import TOKENIZER_FILE, change_tempo, load_engine, pick_device, resolve_model_dir, tokenizer_json  # noqa: PLC0415

            s = cb_settings()
            t0 = time.perf_counter()
            ckpt = Path(s["ckpt"])
            base = resolve_model_dir(os.environ.get("AZCALL_LIVE_CB_MODEL_DIR") or None)
            device = pick_device(env("AZCALL_LIVE_CB_DEVICE", "auto"))
            tok = ckpt / TOKENIZER_FILE if (ckpt / TOKENIZER_FILE).exists() else tokenizer_json(base, "az", CACHE_DIR / "cb-tokenizer")
            engine = load_engine(base, device, ckpt, tok, "az")
            engine.prepare_conditionals(s["ref"], exaggeration=s["exaggeration"])
            guard = s["repetition_guard"]
            if hasattr(cb_models, "set_repetition_guard"):
                cb_models.set_repetition_guard(guard)  # process-wide; "upstream" = chatterbox 0.1.7 as shipped
            elif guard != "upstream":
                log.warning("AZCALL_LIVE_CB_REPETITION_GUARD=%s needs cb_models.set_repetition_guard; using upstream", guard)
            _cb.update(engine=engine, change_tempo=change_tempo, device=device)
            log.info("chatterbox voice loaded in %.1fs: %s ckpt=%s ref=%s device=%s repetition_guard=%s first_letter_fix=%s",
                     time.perf_counter() - t0, cb_tag(s), ckpt, s["ref"], device, guard,
                     getattr(cb_models, "punc_norm_fixed", lambda: False)())
    return _cb


def _cb_infer(engine, text: str, seed: int, s: dict) -> np.ndarray:
    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - a fake engine in a torch-less test env
        pass
    wav = engine.generate(cb_model_text(text), language_id=s["language"], exaggeration=s["exaggeration"],
                          cfg_weight=s["cfg_weight"], temperature=s["temperature"], repetition_penalty=s["repetition_penalty"])
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    return np.asarray(wav, dtype=np.float32).reshape(-1)


def _cb_cache_put(path: Path, pcm: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(pcm)
        os.replace(tmp, path)
    except OSError:
        log.exception("chatterbox chunk cache write failed: %s", path)
        return
    _cb_cache_state["writes"] += 1
    if _cb_cache_state["writes"] % 50 == 0:
        _cb_cache_prune(path.parent.parent)


def _cb_cache_prune(root: Path) -> None:
    """Keep the chunk cache under AZCALL_LIVE_CB_CACHE_MB (default 1024): least recently used entries go first (a hit
    touches its file)."""
    cap = envf("AZCALL_LIVE_CB_CACHE_MB", 1024) * 1e6
    try:
        files = sorted((p.stat().st_mtime, p.stat().st_size, p) for p in root.glob("*/*.pcm"))
        total = sum(size for _, size, _ in files)
        for _, size, p in files:
            if total <= cap:
                break
            p.unlink(missing_ok=True)
            total -= size
    except OSError:
        log.exception("chatterbox chunk cache prune failed")


def cb_chunk_pcm(text: str, seed: int = 0, use_cache: bool = True, cancel: threading.Event | None = None,
                 verify: bool = False) -> bytes:
    """One chunk (<= 14 words) in the native voice -> raw 24 kHz 16-bit mono PCM, from the disk cache when this exact
    (normalised text, seed, settings, checkpoint) was synthesised before, else generated with the duration-guard retry.
    Only accepted (plausible-length) audio is cached. A chunk with nothing to say returns b"" without touching the
    engine or the cache. `cancel` (the reply's stop event) is checked before the engine and between attempts: a
    barge-in frees the single GPU worker after the attempt in progress instead of after all retries."""
    s = cb_settings()
    plain = cb_normalize(text)
    if not cb_speakable(plain):
        log.info("chatterbox chunk skipped, nothing to say: %r", text)
        return b""
    if s["clause_comma"] and text.rstrip().endswith((",", ";", ":")) and plain[-1] not in ",.?!":
        plain += ","  # continuation intonation: chatterbox's punc_norm keeps a final comma, else it appends "."
    cache = cb_cache_dir() if use_cache else None
    path = None
    if cache is not None:
        key = cb_chunk_key(plain + ("|verified" if verify and cb_remote_url() else ""), seed, s, cb_fingerprint(s))
        path = cache / key[:2] / f"{key}.pcm"
        try:
            data = path.read_bytes()
            if data:
                try:
                    os.utime(path)  # LRU for the pruning
                except OSError:
                    pass
                log.info("chatterbox chunk cache hit (%.2fs audio): %r", len(data) / 2 / OUT_SR, plain)
                return data
        except OSError:
            pass
    if cancel is not None and cancel.is_set():
        return b""
    if cb_remote_url():
        t0 = time.perf_counter()
        try:
            pcm = cb_remote_request(plain, seed, s, verify=verify)
        except Exception as exc:  # noqa: BLE001 - a dead/busy server must not end the call: skip the chunk
            log.warning("remote chatterbox chunk failed (%s: %s), chunk skipped", type(exc).__name__, exc)
            return b""
        ok = cb_take_error(len(pcm) // 2, OUT_SR, len(plain), max_s_per_char=CB_MAX_S_PER_CHAR) == 0.0
        audio_s = len(pcm) / 2 / OUT_SR
        log.info("chatterbox chunk (remote) %.2fs audio in %.2fs%s", audio_s, time.perf_counter() - t0,
                 "" if ok else ", IMPLAUSIBLE LENGTH (not cached)")
        if path is not None and ok and pcm:
            _cb_cache_put(path, pcm)
        return pcm
    cb = _cb_load()
    engine = cb["engine"]
    sr = int(engine.sr)
    t0 = time.perf_counter()
    retries = int(envf("AZCALL_LIVE_CB_RETRIES", 3))
    with _cb_lock:
        wav, attempts, ok = cb_generate(lambda t, sd: _cb_infer(engine, t, sd, s), plain, seed, retries, sr,
                                        max_s_per_char=CB_MAX_S_PER_CHAR, cancel=cancel)
    synth_s = time.perf_counter() - t0
    if abs(s["tempo"] - 1.0) > 1e-3:
        wav = cb["change_tempo"](wav, sr, s["tempo"])
    if sr != OUT_SR:
        n = int(len(wav) * OUT_SR / sr)
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav)
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
    audio_s = len(pcm) / 2 / OUT_SR
    status = "" if ok else (", CANCELLED" if attempts < max(0, retries) + 1 else ", IMPLAUSIBLE LENGTH KEPT")
    log.info("chatterbox chunk %.2fs audio in %.2fs (rtf %.2f, %d attempt%s%s): %r", audio_s, synth_s,
             synth_s / max(audio_s, 1e-3), attempts, "" if attempts == 1 else "s", status, plain)
    if path is not None and ok:
        _cb_cache_put(path, pcm)
    return pcm


# ---- remote product voice: AZCALL_LIVE_CB_REMOTE=http://127.0.0.1:8000 sends every chunk to tools/tts-server (POST /tts)
# instead of loading Chatterbox in this process. The tts-server is then the only process with the model (it holds the
# Apple-GPU lock), so the TTS demo and this agent share one copy of the voice. The chunk planning, chunk cache, duration
# guard and clip bank stay here; the server does the takes/retries with its own settings (keep its
# AZCALL_TTS_REPETITION_GUARD / exaggeration / cfg equal to this agent's AZCALL_LIVE_CB_* values: they key the cache).
# AZCALL_LIVE_CB_REMOTE_TIMEOUT (120 s per chunk: on the Mac a chunk may wait behind other GPU work), AZCALL_TTS_TOKEN
# (bearer token, when the server has one). A failed chunk is skipped (logged), never fatal for the call.
def cb_remote_url() -> str:
    return os.environ.get("AZCALL_LIVE_CB_REMOTE", "").strip().rstrip("/")


def _wav_to_pcm(data: bytes) -> bytes:
    """A 16-bit mono WAV (tts-server answer) -> raw PCM at OUT_SR."""
    import io  # noqa: PLC0415
    import wave  # noqa: PLC0415

    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"unexpected wav format: {w.getsampwidth() * 8} bit, {w.getnchannels()} ch")
        sr, pcm = w.getframerate(), w.readframes(w.getnframes())
    if sr != OUT_SR:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        n = int(len(x) * OUT_SR / sr)
        pcm = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16).tobytes()
    return pcm


def cb_remote_request(plain: str, seed: int, s: dict, verify: bool = False) -> bytes:
    """One normalised chunk -> PCM from the remote tts-server: no normalisation, lead-in or pauses on that side (this
    agent adds its own), its early-stop retries and cache apply."""
    url = urllib.parse.urlparse(cb_remote_url())
    body = json.dumps({"text": plain, "normalize": False, "seed": int(seed), "lead_ms": 0, "pause_sentence_ms": 0,
                       "pause_clause_ms": 0, "max_words": 40, "exaggeration": s["exaggeration"],
                       "cfg_weight": s["cfg_weight"], "temperature": s["temperature"],
                       "cfm_steps": int(envf("AZCALL_LIVE_CB_CFM_STEPS", 5)),
                       # a named voice of the tts-server (AZCALL_TTS_VOICES there), e.g. arif-hybrid or female2
                       **({"voice": env("AZCALL_LIVE_CB_VOICE", "")} if env("AZCALL_LIVE_CB_VOICE", "") else {}),
                       # STT read-back + re-take of a chunk with missing words (tts-server Config.verify)
                       **({"verify": True} if verify else {})},
                      ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("AZCALL_TTS_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['AZCALL_TTS_TOKEN']}"
    factory = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = factory(url.netloc, timeout=envf("AZCALL_LIVE_CB_REMOTE_TIMEOUT", 120))
    try:
        conn.request("POST", url.path.rstrip("/") + "/tts", body=body, headers=headers)
        r = conn.getresponse()
        data = r.read()
    finally:
        conn.close()
    if r.status != 200:
        raise RuntimeError(f"tts-server {r.status}: {data[:200]!r}")
    return _wav_to_pcm(data)


def cb_remote_wait(timeout_s: float) -> bool:
    """Wait until the remote tts-server's /health says ready (it loads the model in the background)."""
    url = urllib.parse.urlparse(cb_remote_url())
    factory = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            conn = factory(url.netloc, timeout=5)
            conn.request("GET", url.path.rstrip("/") + "/health")
            if conn.getresponse().status == 200:
                return True
        except OSError:
            pass
        time.sleep(2)
    return False


def _punct_pause_ms(text: str) -> int:
    t = text.rstrip()
    if t.endswith(("?", "!")):
        return 220
    if t.endswith((".", "…")):
        return 140
    if t.endswith((",", ";", ":")):
        return 90
    return 140


def _trim_edges(x: np.ndarray, threshold_db: float = -50.0) -> np.ndarray:
    """Drop leading (<= 300 ms) and trailing 10 ms blocks below threshold_db: chunks are joined with exact pauses."""
    blk = OUT_SR // 100
    nb = len(x) // blk
    if nb == 0:
        return x
    db = 20 * np.log10(np.sqrt(np.mean(x[:nb * blk].reshape(nb, blk) ** 2, axis=1)) + 1e-9)
    lead = 0
    while lead < nb and lead < 30 and db[lead] < threshold_db:
        lead += 1
    trail = nb
    while trail > lead and db[trail - 1] < threshold_db:
        trail -= 1
    return x[lead * blk:(len(x) if trail == nb else trail * blk)]


def _chatterbox_tts(ssml: str, seed: int = 0, use_cache: bool = True) -> bytes:
    """A whole SSML document in the native voice -> raw 24 kHz 16-bit mono PCM: cb_plan(pack=True) chunks, each through
    cb_chunk_pcm(), trimmed and joined with the punctuation pause (220 ms after ?/!, 140 after ., 90 after a clause).
    Used for the fixed clips and tts(); the reply pipeline streams cb_plan() chunks itself (Call.reply/synth).
    RTF on the M4 (MPS) is above 1 (see scripts/local/run_live_local.sh); a GPU gives < 0.3."""
    takes: list[tuple[np.ndarray, str, int | None]] = []
    for text, pause in cb_plan(ssml, pack=True):
        x = _trim_edges(np.frombuffer(cb_chunk_pcm(text, seed, use_cache), dtype=np.int16).astype(np.float32) / 32768.0)
        if len(x):  # an empty (unspeakable) chunk leaves no gap behind
            takes.append((x, text, pause))
    out: list[np.ndarray] = []
    for i, (x, text, pause) in enumerate(takes):
        out.append(x)
        if i < len(takes) - 1:
            gap = pause if pause is not None else _punct_pause_ms(text)
            out.append(np.zeros(int(gap / 1000 * OUT_SR), dtype=np.float32))
    x = np.concatenate(out) if out else np.zeros(int(0.1 * OUT_SR), dtype=np.float32)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


def tts(ssml: str) -> bytes:
    """Azure neural TTS (or local MMS / our Chatterbox voice with AZCALL_LIVE_TTS=mms|chatterbox) -> raw 24 kHz
    16-bit mono PCM over a thread-local keep-alive connection (one retry). The reply pipeline does not use this for
    Chatterbox: it streams cb_plan() chunks through cb_chunk_pcm() on CB_POOL."""
    if LOCAL_TTS == "mms":
        return _mms_tts(ssml)
    if LOCAL_TTS == "chatterbox":
        return _chatterbox_tts(ssml)
    key = os.environ["AZURE_SPEECH_KEY"]
    headers = {"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/ssml+xml",
               "X-Microsoft-OutputFormat": "raw-24khz-16bit-mono-pcm", "User-Agent": "AzCallLive"}
    for attempt in (0, 1):
        try:
            c = tts_conn()
            c.request("POST", "/cognitiveservices/v1", body=ssml.encode("utf-8"), headers=headers)
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError(f"tts {r.status}: {data[:200]!r}")
            return data
        except RECONNECT_ERRORS as exc:
            _drop(_tts_local)
            if attempt:
                raise
            log.info("tts reconnect after %s", type(exc).__name__)
    raise RuntimeError("tts: unreachable")


PROSODY = {"GREETING": (3, 3, 0), "QUESTION": (2, 4, 0), "APOLOGY": (-5, -3, -1), "ACK": (8, 0, 0),
           "NUMBERS": (-8, 0, 0), "CLAUSE": (4, 0, 0), "DEFAULT": (4, 0, 0)}
APOLOGY_STARTS = ("Bağışlayın", "Üzr istəyirəm", "Təəssüf", "Narahat olmayın", "Başa düşürəm")


def classify(piece: str, first_turn: bool, is_first_piece: bool, kind_hint: str | None = None,
             changed: bool = False) -> str:
    p = piece.strip()
    if (first_turn and is_first_piece) or re.match(r"(Salam|Xoş gəlmisiniz)\b", p):  # not 'Salamat qalın'
        return "GREETING"
    if p.endswith("?"):
        return "QUESTION"
    if p.startswith(APOLOGY_STARTS):
        return "APOLOGY"
    if len(p.split()) <= 3:
        return "ACK"
    if re.search(r"\d", p) or changed:
        return "NUMBERS"
    if kind_hint == "CLAUSE" or p.endswith(","):
        return "CLAUSE"
    return "DEFAULT"


def build_ssml(body: str, kind: str, seed) -> str:
    """SSML for one sentence class. `body` is already XML-escaped (may contain <break/> tags). Rate jitter is
    deterministic in `seed` (±1 %), no pitch jitter. AZCALL_LIVE_SSML_PROSODY=0 -> flat +4 %; AZCALL_LIVE_MSTTS=0
    -> no mstts:silence elements (if Azure returns 400 for them on az-AZ)."""
    rate, pitch, vol = PROSODY.get(kind, PROSODY["DEFAULT"])
    if not envflag("AZCALL_LIVE_SSML_PROSODY"):
        rate, pitch, vol = 4, 0, 0
    elif kind not in ("NUMBERS", "ACK"):
        rate += (zlib.crc32(str(seed).encode("utf-8")) % 3) - 1
    rate = int(max(-12, min(10, rate)))
    pitch = int(max(-6, min(6, pitch)))
    tail = "0ms" if kind == "CLAUSE" else "60ms"
    attrs = f' rate="{rate:+d}%"'
    if pitch:
        attrs += f' pitch="{pitch:+d}%"'
    if vol:
        # Azure relative volume is a plain number on its 0..100 scale (no unit); "dB" is rejected with 400.
        attrs += f' volume="{vol * 6:+d}"'
    mstts = ""
    if envflag("AZCALL_LIVE_MSTTS"):
        mstts = ('<mstts:silence type="Leading-exact" value="0ms"/>'
                 f'<mstts:silence type="Tailing-exact" value="{tail}"/>'
                 '<mstts:silence type="Comma-exact" value="180ms"/>')
    return ('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="az-AZ">'
            f'<voice name="{VOICE}">{mstts}<prosody{attrs}>{body}</prosody></voice></speak>')


def postprocess_pcm(raw: bytes, kind: str, text: str, final: bool = False, fade_in_ms: float = 5.0,
                    lead_ms: float = 0.0, pause_ms: int | None = None) -> bytes:
    """Trim Azure padding, loudness-match to -20 dBFS (gain 0.8..1.25, peak cap -1 dBFS), 5/8 ms edge fades and a
    deterministic inter-sentence pause (220 ms after ?/!, 140 ms after ./…, 90 ms after a clause, 0 for clips and
    the final piece). AZCALL_LIVE_TTS_POST=0 keeps only the fades. Chatterbox chunks pass a longer `fade_in_ms` (15),
    `lead_ms` of silence before the first chunk of a reply (150) and `pause_ms` when the chunk plan fixes the pause."""
    if not raw:
        return b""
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    post = envflag("AZCALL_LIVE_TTS_POST")
    blk = OUT_SR // 100  # 10 ms
    if post and len(x) >= blk:
        nb = len(x) // blk
        blocks = x[:nb * blk].reshape(nb, blk)
        rms = np.sqrt(np.mean(blocks ** 2, axis=1))
        db = 20 * np.log10(rms + 1e-9)
        lead = 0
        while lead < nb and lead < 15 and db[lead] < -50:
            lead += 1
        trail = nb
        while trail > lead and db[trail - 1] < -50:
            trail -= 1
        end = len(x) if trail == nb else trail * blk
        x = x[lead * blk:end]
        voiced = rms[lead:trail][db[lead:trail] > -40]
        if len(voiced):
            gain = float(np.clip(0.1 / float(np.sqrt(np.mean(voiced ** 2))), 0.8, 1.25))
            x = x * gain
        x = np.clip(x, -0.891, 0.891)
    x = np.array(x, dtype=np.float32, copy=True)
    fi = min(len(x), int(fade_in_ms / 1000 * OUT_SR))
    fo = min(len(x), int(0.008 * OUT_SR))
    if fi:
        x[:fi] *= np.linspace(0.0, 1.0, fi, endpoint=False, dtype=np.float32)
    if fo:
        x[len(x) - fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    if post:
        t = text.rstrip()
        if kind == "CLIP" or final:
            pause = 0
        elif pause_ms is not None:
            pause = int(pause_ms)
        elif t.endswith(("?", "!")):
            pause = 220
        elif t.endswith((".", "…")):
            pause = 140
        elif kind == "CLAUSE" or t.endswith(","):
            pause = 90
        else:
            pause = 140
        if pause:
            x = np.concatenate([x, np.zeros(int(pause / 1000 * OUT_SR), dtype=np.float32)])
    if lead_ms > 0:
        x = np.concatenate([np.zeros(int(lead_ms / 1000 * OUT_SR), dtype=np.float32), x])
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def rms_db(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -120.0


# ---------------------------------------------------------------------------------------------- clips
Clip = namedtuple("Clip", "text pcm dur")
CLIP_SETS: dict[str, tuple[str, list[str]]] = {
    "GREETING": ("GREETING", ["Kontakt, salam! Arifəm, buyurun, sizi dinləyirəm.",
                              "Salam, Kontakt çağrı mərkəzi, Arifəm, buyurun."]),
    # played BEFORE STT, so they must not claim to have understood anything ('Aydındır' belongs to the LLM). The
    # affirmative ones (Bəli/Hə, see AFFIRMATIVE_RE) are only picked when the caller is answering the agent's question:
    # before a caller's own yes/no question they are heard as the answer ("Bəli. | Yox, çek mütləq lazımdır.").
    "ACK_SHORT": ("ACK", ["Bəli.", "Hə.", "Bir saniyə.", "İndi baxıram."]),
    "ACK_LONG": ("ACK", ["Bəli, bir saniyə.", "Bir saniyə, baxıram.", "Hə, bir saniyə.", "Bir saniyə, yoxlayıram."]),
    "AFTER_ANSWER": ("ACK", ["Bəli, təşəkkür edirəm.", "Hə, bir saniyə.", "Bəli."]),
    "UNHEARD": ("APOLOGY", ["Bağışlayın, eşitmədim, bir də deyə bilərsiniz?",
                            "Üzr istəyirəm, səs bir az pis gəldi, bir də deyin."]),
    "UNHEARD2": ("APOLOGY", ["Bağışlayın, səsiniz çox zəif gəlir. Bir az yüksək və aydın deyə bilərsiniz?"]),
    "RESUME": ("CLAUSE", ["Bəli, deməli,"]),
}
# AZCALL_LIVE_GREETING="Salam, ...|Salam, ..." replaces the greeting texts (one is picked per call). A new text is not in
# the clip bank yet: the chatterbox agent synthesises it once at start-up (unverified, then cached like every clip).
if os.environ.get("AZCALL_LIVE_GREETING", "").strip():
    CLIP_SETS["GREETING"] = ("GREETING", [g.strip() for g in os.environ["AZCALL_LIVE_GREETING"].split("|") if g.strip()])
CLIPS: dict[str, list[Clip]] = {}


def clip_ssml(kind: str, text: str, i: int) -> str:
    return build_ssml(speech_register(speakable(text)), kind, seed=text + str(i))


def clip_cache_path(ssml: str, native: bool | None = None) -> Path:
    """Cache file of a fixed clip. Azure/MMS: sha1(CLIP_VOICE + ssml).pcm. Native (Chatterbox) clips:
    '<voice tag>-<sha1 of checkpoint+reference md5 + voice settings + chunk plan>.pcm', e.g.
    'cb-az-t3-v4.s10000-arif-ex0.5-cfg0.5-1a2b....pcm': independent of the dynamic engine and of the installed
    packages (the chatterbox agent and an MMS agent with AZCALL_LIVE_NATIVE_CLIPS=1, from any venv, share them) and never
    colliding with the older v1/v2 clips. `native=False` gives the dynamic engine's own clip (sha1(VOICE + ssml))."""
    if NATIVE_CLIPS if native is None else native:
        s = cb_settings()
        blob = json.dumps({"fp": cb_fingerprint(s), "voice": _cb_voice(s), "plan": cb_plan(ssml, pack=True)},
                          sort_keys=True, ensure_ascii=False)
        return CACHE_DIR / f"{cb_tag(s)}-{hashlib.sha1(blob.encode('utf-8')).hexdigest()[:16]}.pcm"
    voice = CLIP_VOICE if native is None else VOICE
    return CACHE_DIR / f"{hashlib.sha1((voice + ssml).encode('utf-8')).hexdigest()}.pcm"


def build_clips() -> None:
    """Synthesise (or load from cache/) every clip. Raw engine bytes are cached (clip_cache_path); the
    post-processing runs at load so it can be tuned without re-synthesising. Native clips should be pre-built and
    STT-verified with native_clips.py. A missing one is synthesised here (seed 0, unverified) by the chatterbox agent
    only; an Azure/MMS agent with AZCALL_LIVE_NATIVE_CLIPS=1 never loads Chatterbox (no GPU lock, maybe no package) and
    plays its own voice for that clip instead."""
    CACHE_DIR.mkdir(exist_ok=True)
    for name, (kind, texts) in CLIP_SETS.items():
        entries: list[Clip] = []
        for i, text in enumerate(texts):
            ssml = clip_ssml(kind, text, i)
            path = clip_cache_path(ssml)
            native = NATIVE_CLIPS
            if path.exists():
                raw = path.read_bytes()
            elif NATIVE_CLIPS and LOCAL_TTS == "chatterbox":
                raw = _chatterbox_tts(ssml)  # native clip not pre-built: synthesise it with our voice now
                path.write_bytes(raw)
                log.warning("native clip synthesised unverified (run native_clips.py): %r -> %s", text, path.name)
            else:
                if NATIVE_CLIPS:
                    log.warning("native clip missing (build the bank with native_clips.py): %r uses the %s voice",
                                text, LOCAL_TTS)
                    native = False
                    path = clip_cache_path(ssml, native=False)
                if path.exists():
                    raw = path.read_bytes()
                else:
                    raw = tts(ssml)
                    path.write_bytes(raw)
                    log.info("clip synthesised: %r -> %s", text, path.name)
            pcm = postprocess_pcm(raw, "CLIP", text, fade_in_ms=CB_FADE_MS if native else 5.0)
            entries.append(Clip(text, pcm, len(pcm) / 2 / OUT_SR))
        CLIPS[name] = entries


AFFIRMATIVE_RE = re.compile(r"(?<![\w])(?:bəli|hə)(?![\w])", re.IGNORECASE)


def pick(name: str, avoid: str | None = None, neutral: bool = False) -> Clip | None:
    """A random clip of the set, not the one played last. `neutral` restricts the set to its non-affirmative clips
    ("Bir saniyə.") when one exists."""
    entries = CLIPS.get(name) or []
    if neutral:
        entries = [e for e in entries if not AFFIRMATIVE_RE.search(e.text)] or entries
    if not entries:
        return None
    candidates = [e for e in entries if e.text != avoid] or entries
    return random.choice(candidates)


def _warm_pool(pool: ThreadPoolExecutor, fn, n: int) -> None:
    barrier = threading.Barrier(n, timeout=15)

    def job() -> None:
        try:
            fn()
        finally:
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass

    for f in [pool.submit(job) for _ in range(n)]:
        f.result(timeout=30)


def _connect(conn_factory) -> None:
    c = conn_factory()
    if c.sock is None:
        c.connect()


@app.on_event("startup")
def warm_up() -> None:
    if os.environ.get("AZCALL_LIVE_STT") or STT_MLX:
        try:
            transcribe(np.zeros(SR, dtype=np.float32))
        except Exception:  # noqa: BLE001
            log.exception("stt warm-up failed")
    if LOCAL_TTS == "chatterbox" and cb_remote_url():
        try:
            if not cb_remote_wait(envf("AZCALL_LIVE_CB_REMOTE_WAIT", 900)):
                log.error("remote tts-server %s not ready; clips that are not cached will be silent", cb_remote_url())
            build_clips()
        except Exception:  # noqa: BLE001
            log.exception("remote chatterbox clip cache failed")
    elif LOCAL_TTS == "chatterbox":
        try:
            CB_POOL.submit(_cb_load).result(timeout=900)
            # the first generate() compiles the MPS/CUDA kernels: warm them outside the cache, so the first reply does
            # not pay for it even when all its chunks are cached
            CB_POOL.submit(cb_chunk_pcm, "Salam, eşidirəm.", 0, False).result(timeout=900)
            build_clips()
        except Exception:  # noqa: BLE001
            log.exception("chatterbox warm-up / clip cache failed")
    elif LOCAL_TTS == "mms":
        try:
            TTS_POOL.submit(tts, build_ssml(speakable("Salam."), "ACK", 0)).result(timeout=900)
            build_clips()
        except Exception:  # noqa: BLE001
            log.exception("local tts warm-up / clip cache failed")
    elif os.environ.get("AZURE_SPEECH_REGION") and os.environ.get("AZURE_SPEECH_KEY"):
        try:
            _warm_pool(TTS_POOL, lambda: _connect(tts_conn), 2)
            TTS_POOL.submit(tts, build_ssml(speakable("Salam."), "ACK", 0)).result(timeout=30)
            build_clips()
        except Exception:  # noqa: BLE001
            log.exception("tts warm-up / clip cache failed")
    if LOCAL_LLM or (os.environ.get("AZURE_OPENAI_ENDPOINT") and os.environ.get("AZURE_OPENAI_API_KEY")):
        try:
            _warm_pool(LLM_POOL, lambda: _connect(llm_conn), 2)
        except Exception:  # noqa: BLE001
            log.exception("llm warm-up failed")


# ---------------------------------------------------------------------------------------------- chunker
ABBREV = {"və s.", "ş.", "r.", "say.", "nöm.", "təxm."}
SENTENCE_END = re.compile(r"(?<!\bvə s\.)(?<!\b\d\.)(?<=[.!?…])\s+")
CLAUSE_END = re.compile(r"(?<=[,;:—–])\s+")
SON_RE = re.compile(r"\s*\[\[SON\]\]\s*")


def sanitize(s: str) -> str:
    """Strip markdown, list markers and quotes from a piece of LLM text (everything is spoken)."""
    s = SON_RE.sub(" ", s)
    s = re.sub(r"\*\*|\*|_|#", "", s)
    s = re.sub(r"^\s*[-*•]\s+", "", s)
    s = re.sub(r"^\s*\d+[.)]\s+", "", s)
    s = re.sub(r"[\"“”„«»‘’]|(?<!\w)'|'(?!\w)", "", s)
    s = re.sub(r"\s[-–—]\s", ", ", s)
    return re.sub(r"\s+", " ", s).strip()


# An acknowledgement the model opens with although an affirmative filler already said it. The separator is mandatory:
# "Yaxşı olar ki, ..." (advice), "Yaxşı ki, ..." (fortunately), "Təbii dəri" (leather) and "Düzdür?" are content.
ACK_LEAD_RE = re.compile(r"^(?:Bəli|Hə|Aydındır|Oldu|Baş üstə|Yaxşı|Əlbəttə(?:\s+ki)?|Təbii(?:\s+ki)?|Düzdür)\s*[,.!]\s*",
                         re.IGNORECASE)
# the opener of a piece: its first 1-3 words up to a separator ("Təşəkkür edirəm. Sizə ..." -> "Təşəkkür edirəm")
OPENER_RE = re.compile(r"^(\w+(?:\s+\w+){0,2}?)\s*[,.!]\s*")


def _lower(word: str) -> str:
    return word.replace("İ", "i").replace("I", "ı").lower()


def dedupe_prelude(piece: str, prelude: str | None, tail: str = "") -> str:
    """The filler clip (`prelude`) has already been played, yet gpt-5.4-mini at minimal effort often repeats it
    despite the system note ("Bəli. | Bəli, göndəririk.", "Bəli, təşəkkür edirəm. | Təşəkkür edirəm. ..."). Drops the
    first piece's opener (OPENER_RE) when all its words occur in the filler, and - only after an affirmative filler
    (Bəli/Hə) - any acknowledgement opener (ACK_LEAD_RE): "Hə. | Aydındır, dəqiqləşdirim." After "Bir saniyə." a
    leading "Bəli."/"Düzdür."/"Oldu." is the answer and stays. A 1-word remainder is fine ("Hə. Olar."), but the
    piece is never stripped to nothing unless `tail` (the pieces ACK-merged after it) stands alone; the new first
    word is capitalised (Azerbaijani İ)."""
    if not prelude or not piece:
        return piece
    said = {_lower(w) for w in re.findall(r"\w+", prelude)}
    alone = not tail.strip()
    rest, stripped = piece, False
    for _ in range(3):  # "Hə, bir saniyə, baxıram." after "Hə, bir saniyə." sheds two openers
        m = OPENER_RE.match(rest)
        if not (m and all(_lower(w) in said for w in m.group(1).split())) or (alone and not rest[m.end():]):
            break
        rest, stripped = rest[m.end():], True
    if AFFIRMATIVE_RE.search(prelude):
        m = ACK_LEAD_RE.match(rest)
        if m is not None and (rest[m.end():] or not alone):
            rest, stripped = rest[m.end():], True
    if not stripped:
        return piece
    if rest and not rest[0].isalnum():
        return piece  # "Bəli, …": not an opener followed by content
    return ("İ" if rest[:1] == "i" else rest[:1].upper()) + rest[1:]


class Chunker:
    """Breath-group chunker over streamed deltas: first-clause flush at >= N words (never inside an enumeration),
    sentence splits that respect abbreviations and list numbers, mid-reply micro-sentences (<= 3 words, not
    questions) merged into the next one with their own terminator, 18-word cap, [[SON]] detection and truncation
    handling. The opener is never held: synth()'s 300 ms ACK merge joins it with a quick follower instead.
    feed()/finish() return [(text, kind_hint)]."""

    def __init__(self, first_clause_words: int | None = None, max_words: int = 18) -> None:
        self.first_clause_words = first_clause_words or int(envf("AZCALL_LIVE_FIRST_CLAUSE_WORDS", 5))
        self.max_words = max_words
        self.pending = ""
        self.full = ""
        self.held: str | None = None
        self.emitted = False
        self.truncated = False
        self.ended = False

    def _join_held(self, s: str) -> str:
        if self.held is not None:
            s = self.held + " " + s  # keep the held piece's terminator: '…, düzdür?' must stay a question
            self.held = None
        return s

    def _cap(self, s: str) -> list[str]:
        if len(s.split()) <= self.max_words:
            return [s]
        cuts = [m.end() for m in CLAUSE_END.finditer(s)]
        if not cuts:
            return [s]
        mid = len(s) / 2
        cut = min(cuts, key=lambda i: abs(i - mid))
        left, right = s[:cut].strip(), s[cut:].strip()
        if not left or not right:
            return [s]
        return [left] + self._cap(right)

    def _sentence(self, raw: str, final: bool = False) -> list[tuple[str, str | None]]:
        s = sanitize(raw)
        if not s:
            return []
        s = self._join_held(s)
        # Hold a mid-reply micro-sentence for the next one, but never the opener (first audio must not wait for
        # sentence 2) and never a question/exclamation (its prosody class would be lost).
        if len(s.split()) <= 3 and not final and self.emitted and not s.endswith(("?", "!")):
            self.held = s
            return []
        self.emitted = True
        return [(p, None) for p in self._cap(s)]

    def feed(self, delta: str) -> list[tuple[str, str | None]]:
        self.pending += delta
        self.full += delta
        if "[[" in self.pending and "]]" not in self.pending[self.pending.rindex("[["):]:
            return []  # a [[SON]] marker may be arriving token by token
        self.pending = SON_RE.sub(" ", self.pending) if "[[" in self.pending else self.pending
        out: list[tuple[str, str | None]] = []
        if (not self.emitted and not SENTENCE_END.search(self.pending)
                and len(self.pending.split()) >= self.first_clause_words):
            for m in reversed(list(CLAUSE_END.finditer(self.pending))):
                left, right = self.pending[:m.end()], self.pending[m.end():]
                # never cut inside an enumeration ('Bəli, 3, 6 və 12 aya') and keep >= 3 words on the left
                if re.search(r"\d\s*[,;:]\s*$", left) or re.match(r"\s*\d", right) or len(left.split()) < 3:
                    continue
                self.pending = right
                piece = sanitize(left)
                if piece:
                    out.append((self._join_held(piece), "CLAUSE"))
                    self.emitted = True
                break
        parts = SENTENCE_END.split(self.pending)
        if len(parts) > 1:
            for sentence in parts[:-1]:
                out.extend(self._sentence(sentence))
            self.pending = parts[-1]
        return out

    def finish(self, reason: str | None = None) -> list[tuple[str, str | None]]:
        self.ended = bool(re.search(r"\[\[SON\]\]\s*$", self.full.strip()))
        frag = sanitize(self.pending)
        self.pending = ""
        if reason == "length" and frag and len(frag.split()) < 3:
            self.truncated = True
            frag = ""
        out: list[tuple[str, str | None]] = []
        if frag:
            out.extend(self._sentence(frag, final=True))
        elif self.held is not None:
            out.append((self.held, None))
            self.held = None
        self.emitted = True
        return out

    def remainder(self) -> str:
        parts = [self.held or "", sanitize(self.pending)]
        return " ".join(p for p in parts if p).strip()


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in SENTENCE_END.split(text) if p.strip()]


# ---------------------------------------------------------------------------------------------- call
def early_stream(early: dict):
    """The deltas an early LLM thread (Call.start_early) queued, then whatever it still produces."""
    while True:
        item = early["queue"].get()
        if item is _EARLY_END:
            return
        if isinstance(item, tuple) and item and item[0] == "__error__":
            raise item[1]
        yield item


def alive(task: asyncio.Task | None) -> bool:
    return task is not None and not task.done() and not task.cancelling()


class Call:
    """One WebSocket connection: VAD/end-pointing, STT, reply pipeline, barge-in, clips and the playback timeline."""

    def __init__(self, socket: WebSocket, loop: asyncio.AbstractEventLoop) -> None:
        self.socket, self.loop = socket, loop
        self.closed = False
        self.history: list[dict] = []
        self.gen = 0
        self.play_until = 0.0
        self.noise = 0.004
        self.barge_ms = 0.0
        self.audio_sent = False
        self.reply_task: asyncio.Task | None = None
        self.stops: set[threading.Event] = set()
        self.last_agent_sentence = ""
        self.resume_text = ""
        self.carry_text = ""
        self.merged = False
        self.prelude: str | None = None
        self.early: dict | None = None  # early LLM stream (start_early), adopted or dropped by end_point()
        self.turn_idx = 0
        self.ema_first_audio_ms = 2200.0
        self.miss = 0
        self.last_clip_text: str | None = None
        self.endpoint_t = -1e9
        self.first_turn = True
        # VAD / utterance state
        self.vad = None
        if webrtcvad is not None and envflag("AZCALL_LIVE_VAD"):
            try:
                self.vad = webrtcvad.Vad(int(envf("AZCALL_LIVE_VAD_MODE", 3)))
            except Exception:  # noqa: BLE001
                log.exception("webrtcvad unavailable, falling back to energy VAD")
        elif webrtcvad is None:
            log.warning("webrtcvad not installed: energy-only VAD (pip install webrtcvad-wheels)")
        self.buffer = np.zeros(0, dtype=np.float32)
        self.speaking = False
        self.silence_ms = 0.0
        self.speech_ms = 0.0
        self.onset = 0
        self.last_speech_idx = 0
        self.spec_job: asyncio.Future | None = None
        self.spec_t = 0.0
        self.base_energy = envf("AZCALL_LIVE_ENERGY", 0.012)
        self.barge_gain = envf("AZCALL_LIVE_BARGE_GAIN", 2.2)
        self.barge_need_ms = envf("AZCALL_LIVE_BARGE_MS", 200)
        self.ep_default = envf("AZCALL_LIVE_ENDPOINT_MS", 500)
        self.ep_short = envf("AZCALL_LIVE_ENDPOINT_SHORT_MS", 420)
        self.ep_long = envf("AZCALL_LIVE_ENDPOINT_LONG_MS", 850)
        self.speculative = envflag("AZCALL_LIVE_SPECULATIVE")
        self.ep_hold = envf("AZCALL_LIVE_ENDPOINT_HOLD_MS", 600)
        # the speculative decode (and with it the early LLM start) begins this far into the end-point silence
        self.spec_frac = envf("AZCALL_LIVE_SPEC_FRACTION", 0.35)
        self.fillers = envflag("AZCALL_LIVE_FILLERS")
        # Below this much speech the filler decision waits for the STT text (see end_point): short utterances are
        # where the closings and acknowledgements live, longer ones are complaints and questions.
        self.filler_defer_ms = envf("AZCALL_LIVE_FILLER_DEFER_MS", 2500)

    # ------------------------------------------------------------------ transport
    async def send(self, obj: dict) -> None:
        if self.closed:
            return
        try:
            await self.socket.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001 - WebSocketDisconnect, RuntimeError, ClientDisconnected...
            self.closed = True
            log.debug("send failed: %s", exc)

    async def send_audio(self, pcm: bytes, kind: int, seq: int, flags: int) -> None:
        if self.closed:
            return
        try:
            await self.socket.send_bytes(struct.pack("<IHBB", self.gen, seq & 0xFFFF, kind, flags) + pcm)
        except Exception as exc:  # noqa: BLE001
            self.closed = True
            log.debug("send_bytes failed: %s", exc)
            return
        now = time.perf_counter()
        # mirrors the client: seq 0 starts >= 0.10 s from now (plus network jitter), later frames are gapless.
        # The 0.3 s slack is applied once per run, not per frame.
        self.play_until = max(self.play_until, now + 0.3) + len(pcm) / 2 / OUT_SR

    async def play_clip(self, kind_const: int, clip: Clip) -> None:
        self.gen += 1
        await self.send({"type": "agent_start", "gen": self.gen, "kind": kind_const})
        await self.send({"type": "agent_text", "text": clip.text, "filler": True})
        await self.send_audio(clip.pcm, kind_const, 0, F_FIRST | F_LAST)
        self.last_clip_text = clip.text

    # ------------------------------------------------------------------ barge-in / merge
    async def cut_playback(self) -> None:
        """Stop whatever the client is still playing (greeting, filler, the tail of a finished reply) without
        touching the reply task."""
        await self.send({"type": "interrupted", "gen": self.gen})
        self.play_until = 0.0
        self.barge_ms = 0.0

    async def interrupt(self) -> None:
        """Barge-in: cancel the reply task if one is still running and cut the playback. Interruption follows the
        playback timeline, so it also works after the task has finished but audio is still being played."""
        task = self.reply_task
        if alive(task):
            task.silent = False  # type: ignore[attr-defined]
            task.cancel()
        await self.cut_playback()
        log.info("interrupted gen=%d", self.gen)

    async def merge_pending(self) -> None:
        """Late continuation: the user kept talking before any reply audio was sent. Drop the reply silently and
        prepend its user text to the next utterance."""
        task = self.reply_task
        if not alive(task):
            return
        task.silent = True  # type: ignore[attr-defined]
        task.cancel()
        user_text = getattr(task, "user_text", "")
        if self.history and self.history[-1].get("role") == "user" and self.history[-1].get("content") == user_text:
            self.history.pop()
        self.carry_text = (self.carry_text + " " + user_text).strip()
        self.merged = True  # the next user_text replaces the previous bubble in the UI
        self.prelude = getattr(task, "prelude", None) or self.prelude
        self.barge_ms = 0.0
        log.info("late continuation: merged %r", user_text)

    # ------------------------------------------------------------------ reply pipeline
    async def reply(self, user_text: str | None, prelude: str | None = None,
                    resume_pieces: list[str] | None = None, early: dict | None = None) -> None:
        t_start = time.perf_counter()
        task = asyncio.current_task()
        if user_text is not None:
            self.history.append({"role": "user", "content": user_text})
        resume_clip = pick("RESUME") if resume_pieces is not None else None
        prefix = prelude or (resume_clip.text if resume_clip else ("Bəli, deməli," if resume_pieces is not None else None))
        # an adopted early stream keeps its stop event and holder: barge-in / cancel paths then reach its thread
        stop = early["stop"] if early is not None else threading.Event()
        self.stops.add(stop)
        sentence_q: asyncio.Queue = asyncio.Queue()
        audio_q: asyncio.Queue = asyncio.Queue(maxsize=2)
        chunker = Chunker()
        state: dict = early["holder"] if early is not None else {}
        state.update({"finish": None, "pieces": [], "last_item": None, "error": None})
        spoken: list[str] = []
        spoken_pieces = 0
        first_turn = self.first_turn
        loop = self.loop

        def queue_items(items: list[tuple[str, str | None]], final_last: bool = False) -> None:
            for i, (text, hint) in enumerate(items):
                item = {"text": text, "hint": hint, "final": final_last and i == len(items) - 1}
                state["pieces"].append(text)
                state["last_item"] = item
                loop.call_soon_threadsafe(sentence_q.put_nowait, item)

        def producer() -> None:
            try:
                if resume_pieces is not None:
                    queue_items([(p, None) for p in resume_pieces], final_last=True)
                    return
                stream = early_stream(early) if early is not None else llm_stream(self.history, stop, prelude, holder=state)
                try:
                    for delta in stream:
                        if stop.is_set():
                            break
                        if isinstance(delta, tuple):
                            state["finish"] = delta[1]
                            continue
                        if "t_first" not in state:
                            state["t_first"] = time.perf_counter()
                            log.info("llm first text after %d ms%s", (state["t_first"] - t_start) * 1000,
                                     " (early stream)" if early is not None else "")
                        queue_items(chunker.feed(delta))
                finally:
                    stream.close()
                if not stop.is_set():
                    tail = chunker.finish(state["finish"])
                    if tail:
                        queue_items(tail, final_last=True)
                    elif state["last_item"] is not None:
                        state["last_item"]["final"] = True
                    log.info("llm finish_reason=%s ended=%s truncated=%s", state["finish"], chunker.ended, chunker.truncated)
            except Exception as exc:  # noqa: BLE001
                if stop.is_set():  # barge-in / late continuation closed the stream under us: not a failure
                    log.info("llm stream aborted (%s)", type(exc).__name__)
                    return
                state["error"] = str(exc)
                log.exception("llm stream failed")
                loop.call_soon_threadsafe(sentence_q.put_nowait, {"error": str(exc)})
            finally:
                loop.call_soon_threadsafe(sentence_q.put_nowait, None)

        def discard(item) -> None:
            """A prefetched TTS future the sender will never await: retrieve its result so a failure does not
            surface as 'Future exception was never retrieved'."""
            fut = item.get("fut") if isinstance(item, dict) else None
            if fut is not None:
                if item.get("cb") and not fut.done():
                    fut.cancel()  # a queued Chatterbox chunk must not hold the single GPU worker after a barge-in
                fut.add_done_callback(lambda f: None if f.cancelled() else f.exception())

        def end_audio_q() -> None:
            """Non-blocking terminator for audio_q, used when synth did not finish normally."""
            while True:
                try:
                    audio_q.put_nowait(None)
                    return
                except asyncio.QueueFull:
                    try:
                        discard(audio_q.get_nowait())
                    except asyncio.QueueEmpty:
                        pass

        async def synth() -> None:
            is_first_piece = True
            terminated = False
            try:
                while True:
                    item = await sentence_q.get()
                    if item is None:
                        break
                    if "error" in item:
                        await audio_q.put(item)
                        break
                    texts = [item]
                    done_after = False
                    # ACK merge: a <= 3-word piece waits up to 300 ms for the next piece -> one SSML document.
                    # Chatterbox only joins pieces under 3 words (cb_chunks), so a 3-word opener goes at once there.
                    ack_words = 2 if LOCAL_TTS == "chatterbox" else 3
                    n_words = len(item["text"].split())
                    # a 2-word opener ("Bəli, olar.") is a fine first chunk on its own: cb_first_split would cut a
                    # merged one there again, so waiting for its follower only delays the first audio
                    quick_opener = (LOCAL_TTS == "chatterbox" and is_first_piece and CB_FIRST_WORDS > 0
                                    and cb_opener_ok(item["text"]))
                    if n_words <= ack_words and not item["final"] and not quick_opener:
                        try:
                            nxt = await asyncio.wait_for(sentence_q.get(), 0.3)
                            if nxt is None:
                                done_after = True
                            elif "error" in nxt:
                                done_after = True
                                await audio_q.put(nxt)
                            else:
                                texts.append(nxt)
                        except asyncio.TimeoutError:
                            pass
                    n_pieces = len(texts)  # resume accounting counts the LLM's pieces, even one dropped below
                    if is_first_piece and prelude:
                        # the filler already acknowledged the caller: a repeated opener is neither synthesised nor shown
                        head = dedupe_prelude(texts[0]["text"], prelude, tail=" ".join(t["text"] for t in texts[1:]))
                        if head != texts[0]["text"]:
                            log.info("prelude dedupe: %r -> %r", texts[0]["text"], head)
                            if head:
                                texts[0]["text"] = head
                            else:
                                texts = texts[1:]  # the opener was only the acknowledgement; the merged follower stays
                    # `changed` (slow NUMBERS prosody) must only reflect digit expansion, not register rewrites
                    spoken_forms = [speakable(t["text"]) for t in texts]
                    changed = any(sp != escape_xml(t["text"]) for sp, t in zip(spoken_forms, texts))
                    bodies = [speech_register(sp) for sp in spoken_forms]
                    last = texts[-1]
                    kind = classify(last["text"], first_turn, is_first_piece, last["hint"], changed)
                    body = ' <break time="220ms"/> '.join(bodies)
                    ui_text = " ".join(t["text"] for t in texts)
                    ssml = build_ssml(body, kind, seed=f"{ui_text}|{self.turn_idx}")
                    t_submit = time.perf_counter()
                    if LOCAL_TTS == "chatterbox":
                        # stream the piece chunk by chunk (<= 14 words, FIFO on the single GPU worker): the first chunk
                        # is sent while the next ones are still synthesised. Only the first chunk carries the UI text
                        # and the resume count; only the last one inherits the piece's `final` flag. A piece with
                        # nothing to say (an emoji) keeps one silent item for that accounting. `stop` (set on barge-in
                        # or when the reply ends) lets the chunk being synthesised skip its remaining retries.
                        plan = cb_plan(ssml) or [(ui_text, None)]
                        if is_first_piece:
                            plan = cb_first_split(plan)
                        for j, (chunk, pause) in enumerate(plan):
                            # every chunk but the reply's very first is read back by the tts-server's STT and re-made
                            # when words are missing: it is synthesised while earlier audio plays, so the check costs
                            # no latency; the first chunk is not checked (first-audio time). AZCALL_LIVE_CB_VERIFY=0 off.
                            verify = not (is_first_piece and j == 0) and env("AZCALL_LIVE_CB_VERIFY", "1") != "0"
                            fut = loop.run_in_executor(CB_POOL, cb_chunk_pcm, chunk, 0, True, stop, verify)
                            cb_item = {"fut": fut, "text": ui_text if j == 0 else "", "ptext": chunk, "pause": pause,
                                       "kind": kind, "item": last if j == len(plan) - 1 else {"final": False},
                                       "n": n_pieces if j == 0 else 0, "t": t_submit, "cb": True}
                            try:
                                await audio_q.put(cb_item)
                            except asyncio.CancelledError:
                                discard(cb_item)  # cancelled while the queue was full: the chunk must not run
                                raise
                    else:
                        fut = loop.run_in_executor(TTS_POOL, tts, ssml)
                        await audio_q.put({"fut": fut, "text": ui_text, "kind": kind, "item": last, "n": n_pieces,
                                           "t": t_submit})
                    is_first_piece = False
                    if done_after:
                        break
                await audio_q.put(None)
                terminated = True
            finally:
                if not terminated:
                    end_audio_q()

        async def sender() -> None:
            nonlocal spoken_pieces
            seq = 0
            if resume_pieces is not None:
                self.gen += 1
                await self.send({"type": "agent_start", "gen": self.gen, "kind": K_RESUME})
                if resume_clip is not None:
                    await self.send({"type": "agent_text", "text": resume_clip.text, "filler": True})
                    self.audio_sent = True
                    await self.send_audio(resume_clip.pcm, K_RESUME, 0, F_FIRST)
                    seq = 1
            lead_done = seq > 0  # after the resume clip the reply continues without a lead-in
            while True:
                item = await audio_q.get()
                if item is None:
                    break
                if "error" in item:
                    raise RuntimeError(item["error"])
                raw = await item["fut"]
                tts_ms = (time.perf_counter() - item["t"]) * 1000
                final = bool(item["item"]["final"])
                cb = bool(item.get("cb"))
                # Chatterbox: 15 ms fade-in on every chunk, lead-in silence before the reply's first audible chunk only
                pcm = postprocess_pcm(raw, item["kind"], item.get("ptext") or item["text"], final=final,
                                      fade_in_ms=CB_FADE_MS if cb else 5.0,
                                      lead_ms=CB_LEAD_MS if cb and not lead_done else 0.0, pause_ms=item.get("pause"))
                lead_done = lead_done or bool(pcm)
                if seq == 0:
                    self.gen += 1
                    self.barge_ms = 0.0  # noise heard while the LLM was thinking must not pre-arm the barge-in
                    await self.send({"type": "agent_start", "gen": self.gen, "kind": K_REPLY})
                    first_audio_ms = (time.perf_counter() - t_start) * 1000
                    self.ema_first_audio_ms = 0.7 * self.ema_first_audio_ms + 0.3 * first_audio_ms
                    await self.send({"type": "metric", "first_audio_ms": round(first_audio_ms)})
                if task is not None and task.cancelling():
                    return
                # pacing: stay <= PACE_LEAD_S ahead of the playback timeline (TTS prefetch continues in audio_q)
                ahead = self.play_until - time.perf_counter() - PACE_LEAD_S
                if ahead > 0:
                    await asyncio.sleep(ahead)
                if task is not None and task.cancelling():
                    return
                self.audio_sent = True
                if item["text"]:  # a follow-up Chatterbox chunk of a piece whose text is already shown
                    await self.send({"type": "agent_text", "text": item["text"]})
                    self.last_agent_sentence = item["text"]
                flags = (F_FIRST if seq == 0 else 0) | (F_LAST if final else 0)
                await self.send_audio(pcm, K_REPLY, seq, flags)
                if item["text"]:
                    spoken.append(item["text"])
                spoken_pieces += item["n"]
                seq += 1
                log.info("tts kind=%s tts_ms=%d rms_db=%.1f final=%s text=%r", item["kind"], tts_ms, rms_db(pcm),
                         final, item.get("ptext") or item["text"])
            if chunker.truncated:
                await self.send({"type": "agent_text", "text": "…", "append": True})

        synth_task = asyncio.create_task(synth())
        sender_task = asyncio.create_task(sender())
        llm_future = loop.run_in_executor(LLM_POOL, producer)
        llm_future.add_done_callback(lambda f: None if f.cancelled() else f.exception())  # producer logs itself
        cancelled = False
        silent = False
        try:
            await sender_task
            await synth_task
            content = " ".join(spoken).strip()
            if prefix:
                content = (prefix + " " + content).strip()
            if content:
                self.history.append({"role": "assistant", "content": content})
            await self.send({"type": "agent_done", "total_ms": round((time.perf_counter() - t_start) * 1000)})
            if chunker.ended:
                await self.send({"type": "call_end"})
        except asyncio.CancelledError:
            cancelled = True
            silent = bool(getattr(task, "silent", False))
            synth_task.cancel()
            sender_task.cancel()
            if not silent:
                content = " ".join(spoken).strip()
                if prefix:
                    content = (prefix + " " + content).strip()
                self.history.append({"role": "assistant", "content": content})
                self.history.append({"role": "system", "content": INTERRUPT_NOTE})
            raise
        except Exception:  # noqa: BLE001
            log.exception("reply failed")
            await self.send({"type": "agent_done", "total_ms": round((time.perf_counter() - t_start) * 1000),
                             "error": True})
        finally:
            stop.set()  # no further deltas are fed; the producer thread drops its connection on exit
            self.stops.discard(stop)
            if not llm_future.done():
                abort_llm(state)  # do not wait for the thread: unblock a stalled socket read instead
            # Whatever path got us here, both pipeline tasks must end now: after a TTS failure the sender is dead
            # while synth is parked on the full audio_q, and gather() alone would hang this task forever.
            synth_task.cancel()
            sender_task.cancel()
            await asyncio.gather(synth_task, sender_task, return_exceptions=True)
            while True:
                try:
                    discard(audio_q.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if self.reply_task is task:  # a superseded task must not touch the live turn's state
                self.audio_sent = False
                self.first_turn = False
                if cancelled and not silent:
                    unspoken = state["pieces"][spoken_pieces:]
                    rest = chunker.remainder()
                    self.resume_text = sanitize(" ".join(unspoken + ([rest] if rest else [])))
                    log.info("interrupt: spoken=%d pieces, resume=%r", len(spoken), self.resume_text[:80])

    def start_early(self, job: asyncio.Future) -> None:
        """Done-callback of a speculative decode: start the LLM for its text if it is still the live decode, reads as
        a finished sentence and nothing else is going on (no reply, no playback, no carried or resumed text)."""
        if not EARLY_LLM or job is not self.spec_job or not self.speaking or self.early is not None or self.closed:
            return
        if job.cancelled() or job.exception() is not None:
            return
        text = job.result()[0].strip()
        if (not re.sub(r"[^\w]", "", text) or unfinished(text) or is_backchannel(text) or alive(self.reply_task)
                or time.perf_counter() < self.play_until or self.carry_text or self.resume_text or self.prelude):
            return
        stop, holder, q = threading.Event(), {}, queue.Queue()
        history = self.history + [{"role": "user", "content": text}]

        def run() -> None:
            stream = llm_stream(history, stop, None, holder=holder)
            try:
                for item in stream:
                    q.put(item)
                    if stop.is_set():
                        break
            except Exception as exc:  # noqa: BLE001 - handed to the reply that adopts this stream
                q.put(("__error__", exc))
            finally:
                stream.close()
                q.put(_EARLY_END)

        self.early = {"text": text, "stop": stop, "holder": holder, "queue": q, "t": time.perf_counter()}
        # its own thread, not LLM_POOL: a dropped early request blocks until its response headers arrive (~1 s), and a
        # few of those parked in the pool made the next reply's producer queue behind them (3.5 s first audio)
        threading.Thread(target=run, name="llm-early", daemon=True).start()

    def drop_early(self) -> None:
        early, self.early = self.early, None
        if early is not None:
            log.info("early llm dropped (%d ms after its start)", (time.perf_counter() - early["t"]) * 1000)
            early["stop"].set()
            abort_llm(early["holder"])

    async def speak_only(self, text: str) -> None:
        await self.reply(None, None, resume_pieces=split_sentences(text) or [text])

    # ------------------------------------------------------------------ VAD / frames
    def endpoint(self) -> tuple[str, float]:
        last = self.last_agent_sentence.rstrip()
        lower = last.lower()
        if self.speech_ms > 4000 or any(c in last or c.lower() in lower for c in NUMBER_CUES):
            return "LONG", self.ep_long
        if last.endswith("?") and self.speech_ms < 2500:
            return "SHORT", (self.ep_short if self.vad is not None else 480.0)
        return "DEFAULT", self.ep_default

    async def handle_frame(self, data: bytes) -> None:
        frame = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if not len(frame):
            return
        rms = float(np.sqrt(np.mean(frame ** 2)))
        ms = len(frame) / SR * 1000
        now = time.perf_counter()
        playing = now < self.play_until
        thr = max(self.base_energy, 3.0 * self.noise)
        if playing:
            thr = max(thr * self.barge_gain, 0.03)
        loud = rms > thr
        self.barge_ms = self.barge_ms + ms if loud else max(0.0, self.barge_ms - ms / 2)
        vad_sp: bool | None = None
        if self.vad is not None and len(data) == 640:
            try:
                vad_sp = bool(self.vad.is_speech(data, SR))
            except Exception:  # noqa: BLE001
                vad_sp = None
        is_sp = (vad_sp and rms > max(0.006, 3.0 * self.noise)) if vad_sp is not None else loud
        if playing and not loud:
            is_sp = False  # echo guard while the agent is talking
        # adaptive floor from non-speech frames (VAD-gated, not energy-gated, so steady fan/AC noise can raise it):
        # fast down, slow up, clamped.
        if not self.speaking and not playing and not (vad_sp if vad_sp is not None else False):
            rate = 0.05 if rms < self.noise else 0.01
            self.noise = min(0.05, max(0.001, (1.0 - rate) * self.noise + rate * rms))
        elif vad_sp is None and self.speaking and self.speech_ms > 15000:
            # energy-only fallback: 15 s of uninterrupted 'speech' is steady room noise, not a caller -> recalibrate
            self.noise = min(0.05, max(0.001, rms))
            self.speaking, self.speech_ms, self.silence_ms, self.onset, self.spec_job = False, 0.0, 0.0, 0, None
            self.buffer = np.zeros(0, dtype=np.float32)
            self.drop_early()
            log.warning("energy VAD: continuous input for 15 s treated as noise, floor=%.3f", self.noise)
            return
        # server-authoritative barge-in / late-continuation merge, driven by the playback timeline: a finished
        # reply task whose audio is still playing (and the greeting / clips) can be interrupted too.
        if alive(self.reply_task) and not self.audio_sent:
            if self.barge_ms >= 400 and now - self.endpoint_t < 1.5:
                await self.merge_pending()
                if playing:
                    await self.cut_playback()  # the user is still talking: stop the filler clip
        elif playing and self.barge_ms >= self.barge_need_ms:
            log.info("barge-in: barge_ms=%.0f rms=%.3f thr=%.3f task_alive=%s", self.barge_ms, rms, thr,
                     alive(self.reply_task))
            await self.interrupt()
        if not self.speaking:
            # keep a 400 ms pre-roll so the first phonemes are not lost
            self.buffer = np.concatenate([self.buffer, frame])[-int(0.4 * SR):]
            self.onset = self.onset + 1 if is_sp else 0
            if self.onset >= 2:
                self.speaking = True
                self.speech_ms = 2 * ms
                self.silence_ms = 0.0
                self.last_speech_idx = len(self.buffer)
                self.spec_job = None
            return
        self.buffer = np.concatenate([self.buffer, frame])
        if is_sp:
            self.speech_ms += ms
            self.silence_ms = 0.0
            self.last_speech_idx = len(self.buffer)
            if self.spec_job is not None:
                log.debug("speculative decode discarded (speech resumed)")
                self.spec_job = None
            self.drop_early()
            return
        self.silence_ms += ms
        mode, endpoint_ms = self.endpoint()
        if (self.speculative and self.spec_job is None and mode != "LONG" and self.silence_ms >= max(160.0, endpoint_ms * self.spec_frac)
                and self.speech_ms >= 250):
            self.spec_job = self.loop.run_in_executor(STT_POOL, decode, condition(self.buffer.copy(), self.last_speech_idx))
            self.spec_job.add_done_callback(self.start_early)
            self.spec_t = now
        if self.silence_ms >= endpoint_ms:
            if (self.ep_hold > 0 and self.silence_ms < endpoint_ms + self.ep_hold and self.speech_ms >= 600
                    and unfinished(speculative_text(self.spec_job))):
                return  # mid-sentence pause: keep listening (a new speech frame resets silence and the spec decode)
            await self.end_point(mode, endpoint_ms)

    async def end_point(self, mode: str, endpoint_ms: float) -> None:
        t_ep = time.perf_counter()
        buffer, self.buffer = self.buffer, np.zeros(0, dtype=np.float32)
        speech_ms, spec_job, last_idx = self.speech_ms, self.spec_job, self.last_speech_idx
        self.speaking, self.silence_ms, self.speech_ms, self.onset, self.spec_job = False, 0.0, 0.0, 0, None
        if speech_ms < 250:
            return  # a tap or a cough
        self.endpoint_t = t_ep
        self.barge_ms = 0.0  # the leaky counter must only see loud input that arrives AFTER this turn ended
        self.turn_idx += 1
        if alive(self.reply_task):
            if self.audio_sent:
                await self.interrupt()
            else:
                await self.merge_pending()
        elif t_ep < self.play_until:
            await self.interrupt()  # spoke over the tail of a finished reply / clip: cut it instead of queueing behind it
        # Neutral acknowledgement clip. Never: every third turn, after a merge, for very short utterances (a greeting,
        # 'hə'), on the caller's first turn, while a barged-in reply awaits resume. Otherwise the decision needs the
        # text, and the speculative decode (~1.25 s on CPU, started <= 250 ms before the end-point) is practically
        # never done here. A long utterance is a complaint or a question, so its clip plays now and covers the STT;
        # a short one may be a closing ("Yaxşı, sağ olun." -> "Bir saniyə. | Baş üstə..." was observed), so its clip is
        # decided on the decoded text and, when substantive, played late: it then covers only the LLM/TTS latency,
        # and the reply queues gaplessly behind it (client: seq 0 starts after whatever is still playing).
        spec_text = speculative_text(spec_job)
        early, self.early = self.early, None
        if early is not None and not (spec_text is not None and early["text"] == spec_text.strip()):
            self.early = early
            self.drop_early()
            early = None
        eligible = (self.fillers and speech_ms >= 800 and not self.resume_text and self.turn_idx != 1
                    and self.turn_idx % 3 != 2 and not alive(self.reply_task) and not self.carry_text and bool(CLIPS))
        deferred = False
        if early is not None:
            eligible = False  # the reply is already on its way: no acknowledgement clip
        if eligible and spec_text is not None:
            if not filler_redundant(spec_text):
                await self.ack_filler(speech_ms, t_ep)
        elif eligible and speech_ms >= self.filler_defer_ms:
            await self.ack_filler(speech_ms, t_ep)
        elif eligible:
            deferred = True
        t0 = time.perf_counter()
        speculative = spec_job is not None
        try:
            if spec_job is not None:
                text, nsp, total_ms = await spec_job
            else:
                text, nsp, total_ms = await self.loop.run_in_executor(STT_POOL, decode, condition(buffer, last_idx))
        except Exception:  # noqa: BLE001 - a failed decode must not take the connection down
            log.exception("stt failed")
            text, nsp, total_ms = "", 1.0, 0.0
        stt_ms = (time.perf_counter() - t0) * 1000
        text = text.strip()
        if self.carry_text:
            text = (self.carry_text + " " + text).strip()
            self.carry_text = ""
        if early is not None and (text != early["text"] or self.prelude):
            self.early = early
            self.drop_early()
            early = None
        log.info("turn=%d mode=%s endpoint_ms=%.0f speech_ms=%.0f stt_ms=%d stt_total_ms=%d speculative=%s nsp=%.2f text=%r",
                 self.turn_idx, mode, endpoint_ms, speech_ms, stt_ms, total_ms, speculative, nsp, text)
        if deferred and re.sub(r"[^\w]", "", text) and not filler_redundant(text) and not is_backchannel(text):
            await self.ack_filler(speech_ms, t_ep, late=True)  # before user_text: same message order as an early clip
        await self.send({"type": "user_text", "text": text, "stt_ms": round(stt_ms), "stt_total_ms": round(total_ms),
                         "audio_ms": round(len(buffer) / SR * 1000), "no_speech_prob": round(nsp, 3),
                         "speculative": speculative, "replace": self.merged})
        self.merged = False
        if early is not None and (not re.sub(r"[^\w]", "", text) or is_backchannel(text)):
            self.early = early
            self.drop_early()
            early = None
        if not re.sub(r"[^\w]", "", text):
            if speech_ms >= 700 and not alive(self.reply_task):
                self.miss += 1
                clip = pick("UNHEARD2" if self.miss >= 2 else "UNHEARD", avoid=self.last_clip_text)
                if clip is not None:
                    await self.play_clip(K_UNHEARD, clip)
            self.prelude = None
            await self.send({"type": "listening"})
            return
        self.miss = 0
        if is_backchannel(text) and not self.last_agent_sentence.rstrip().endswith("?"):
            self.prelude = None
            if self.resume_text:
                resume, self.resume_text = self.resume_text, ""
                self.reply_task = asyncio.create_task(self.speak_only(resume))
            else:
                await self.send({"type": "listening"})
            return
        self.resume_text = ""
        prelude, self.prelude = self.prelude, None
        if early is not None:
            log.info("early llm adopted (started %d ms before the end-point)", (t_ep - early["t"]) * 1000)
        self.reply_task = asyncio.create_task(self.reply(text, prelude, early=early))
        self.reply_task.user_text = text  # type: ignore[attr-defined]
        self.reply_task.prelude = prelude  # type: ignore[attr-defined]

    async def ack_filler(self, speech_ms: float, t_ep: float, late: bool = False) -> None:
        """Play an acknowledgement clip and keep its text as the reply's prelude. AFTER_ANSWER after a short answer
        to the agent's question, else ACK_LONG / ACK_SHORT by the expected first-audio latency. When the agent did
        not ask anything the caller may have asked a yes/no question, so only the non-affirmative clips qualify:
        'Bəli. | Yox, çek mütləq lazımdır.' is a yes-then-no to the caller."""
        asked = self.last_agent_sentence.rstrip().endswith("?")
        if asked and speech_ms < 1200:
            name = "AFTER_ANSWER"
        else:
            name = "ACK_LONG" if self.ema_first_audio_ms > 1400 else "ACK_SHORT"
        clip = pick(name, avoid=self.last_clip_text, neutral=not asked)
        if clip is not None:
            await self.play_clip(K_FILLER, clip)
            self.prelude = clip.text
            log.info("filler=%r late=%s filler_sent_ms=%d", clip.text, late, (time.perf_counter() - t_ep) * 1000)

    # ------------------------------------------------------------------ main loop
    async def run(self) -> None:
        await self.send({"type": "ready", "proto": PROTO, "out_sr": OUT_SR, "persona": PERSONA[:80]})
        if CLAUDE_ON:
            LLM_POOL.submit(warm_claude)  # while the greeting plays: the first real reply skips the ~3 s cold start
        greeting = pick("GREETING")
        if greeting is not None:
            await self.play_clip(K_GREETING, greeting)
            self.history.append({"role": "assistant", "content": greeting.text})
            self.last_agent_sentence = greeting.text
            self.first_turn = False
            await self.send({"type": "listening"})
        try:
            while not self.closed:
                message = await self.socket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("text"):
                    try:
                        event = json.loads(message["text"])
                    except ValueError:
                        continue
                    kind = event.get("type")
                    if kind == "ping":
                        await self.send({"type": "pong"})
                    elif kind == "interrupt":
                        now = time.perf_counter()
                        if now > self.play_until:
                            log.debug("client interrupt ignored (nothing playing)")
                        elif alive(self.reply_task) and not self.audio_sent:
                            log.info("client interrupt: filler cut, reply pending")
                            await self.cut_playback()  # only the filler is audible; the reply itself has not started
                        else:
                            log.info("client interrupt honoured")
                            await self.interrupt()
                    continue
                data = message.get("bytes")
                if data:
                    await self.handle_frame(data)
        except WebSocketDisconnect:
            pass
        finally:
            self.closed = True
            self.drop_early()
            for stop in list(self.stops):
                stop.set()
            if alive(self.reply_task):
                self.reply_task.silent = True  # type: ignore[attr-defined]
                self.reply_task.cancel()
            log.info("call closed after %d turns", self.turn_idx)


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse((HERE / "index.html").read_text(encoding="utf-8"))


@app.websocket("/ws")
async def ws(socket: WebSocket) -> None:
    await socket.accept()
    call = Call(socket, asyncio.get_running_loop())
    await call.run()
