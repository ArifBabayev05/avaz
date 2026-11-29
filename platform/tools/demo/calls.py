"""Speech-to-text, speaker turns and operator/customer roles for the AzCall demo - fully local, no cloud keys.

Reuses the engine (engine/azcall): PyAV decoding (audio.decode_audio), true-stereo detection and per-channel VAD turns
(diarization.has_separate_stereo_channels / _stereo_channel_diarization), word -> speaker attribution
(roles.assign_speakers), the lexical operator score and its confidence (roles.infer_roles / role_confidence) and the
faster-whisper segment conversion (transcription.WhisperTranscriber._convert_segments). STT = our fine-tuned Whisper
(CTranslate2 soup-v124, CPU int8).

What is NOT on this Mac: the engine's sherpa-onnx diarization models (pyannote segmentation ONNX + speaker-embedding
ONNX, downloaded by engine/azcall/model_bootstrap.py into the Docker volumes on first `npm run engine:up`). Mono calls
therefore use a local fallback (LocalEcapaDiarizer): webrtcvad speech regions -> 1.5 s windows (0.5 s hop) -> ECAPA
speaker embeddings (speechbrain/spkrec-ecapa-voxceleb, already in the Hugging Face cache) -> 2-way clustering ->
per-frame scores -> turns with a confidence. It cannot see overlapping speech; uncertain turns are flagged, never
presented as certain.

Roles:
* stereo (two separate legs): each channel is one speaker, so who-said-what is exact. Only "which channel is the
  operator" is decided: greeting / service phrases ("buyurun", "necə kömək edə bilərəm", "xoş gördük", ...), customer
  phrases ("istəyirəm", "sifarişim", ...), and who spoke first. The decision, its reasons and its strength are returned;
  the UI swaps the two roles with one click.
* mono: speakers come from the fallback diarizer, roles from the same lexical decision; a turn is marked uncertain when
  its speaker evidence is weak (low ECAPA margin, short turn, words outside a turn) or when the role decision itself is
  weak.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("azcall.demo.calls")


def _engine():
    """Import the engine submodules without engine/azcall/__init__.py (that pulls the full pipeline -> cryptography, which
    the ML venv does not have). Returns a namespace with the modules used here."""
    if "azcall" not in sys.modules:
        pkg = types.ModuleType("azcall")
        pkg.__path__ = [str(ROOT / "engine" / "azcall")]  # type: ignore[attr-defined]
        sys.modules["azcall"] = pkg
    from azcall import audio, diarization, models, roles, transcription  # noqa: PLC0415

    return types.SimpleNamespace(audio=audio, diarization=diarization, models=models, roles=roles,
                                 transcription=transcription)


E = _engine()

SR = 16000
MAX_DURATION_S = float(os.environ.get("AZCALL_DEMO_MAX_AUDIO_S", 15 * 60))
STT_MODEL = os.environ.get("AZCALL_DEMO_STT", str(ROOT / "work" / "azure-mirror" / "models" / "azcall-asr-soup-v124-ct2-float16"))
STT_COMPUTE = os.environ.get("AZCALL_DEMO_STT_COMPUTE", "int8")
STT_THREADS = int(os.environ.get("AZCALL_DEMO_STT_THREADS", "6"))
ECAPA_DIR = Path(os.environ.get("AZCALL_DEMO_ECAPA_DIR", str(Path.home() / "AzCallLocal" / "demo" / "models" / "ecapa")))

# ---------------------------------------------------------------------------------------------- role cues
# Added on top of engine roles.OPERATOR_CUES (bank/call-centre phrases); weights on the same scale.
EXTRA_OPERATOR_CUES: tuple[tuple[str, float], ...] = (
    ("sizi dinləyirəm", 3.0), ("xoş gördük", 2.0), ("kömək edə bilərəm", 3.0), ("zəng etdiyiniz üçün", 3.0),
    ("xidmətinizdəyəm", 3.0), ("operatoru", 1.5), ("operatordur", 1.5), ("mən operator", 3.0), ("dəstək xidməti", 2.5),
    ("bir dəqiqə gözləyin", 1.5), ("yoxlayıram", 1.2), ("baxıram", 0.8), ("başqa sualınız", 2.5), ("xoş gün", 1.0),
    ("dinləyir", 2.5), ("xətti", 1.5), ("əlbəttə", 1.0), ("nömrəsini deyin", 1.5), ("göndərin", 0.8),
    ("narahat olmayın", 2.5), ("sizə uyğundur", 2.0), ("xahiş edirəm", 1.0), ("eşidirəm", 1.0),
)
# the operator speaks for the company: "ustamız", "mağazamız", "kuryerimiz" (1st person plural possessive)
COMPANY_WE_RE = re.compile(r"\b\w{3,}(?:ımız|imiz|umuz|ümüz)\b")
CUSTOMER_CUES: tuple[tuple[str, float], ...] = (
    ("istəyirəm", 1.0), ("istəyirdim", 1.5), ("sifarişim", 1.5), ("almışam", 1.5), ("almışdım", 1.5),
    ("sualım var", 2.0), ("zəng edirəm", 1.0), ("öyrənmək istəyirəm", 1.5), ("mənim", 0.4), ("gəlməyib", 1.0),
    ("nə vaxt gələcək", 1.5), ("şikayət", 1.0), ("lazımdır", 0.8), ("verin", 0.8), ("mən də", 0.3),
    ("aldığım", 1.5), ("nə edim", 1.0), ("nə eləyim", 1.0), ("eşidirsiniz", 1.0),
)
GREETING_CUES = ("buyurun", "sizi dinləyirəm", "necə kömək", "kömək edə bilərəm", "xoş gördük", "çağrı mərkəzi",
                 "zəng etdiyiniz üçün", "xidmətinizdəyəm", "dəstək xidməti", "dinləyir", "xətti")
# role decision strength -> UI wording; `certain` only for "high"
STRONG_MARGIN, MEDIUM_MARGIN = 3.0, 1.5


def _count(text: str, cues) -> list[tuple[str, float, int]]:
    out = []
    for cue, weight in cues:
        n = len(re.findall(r"(?<![\wəğıöşüç])" + re.escape(cue), text))
        if n:
            out.append((cue, weight, n))
    return out


@dataclass
class RoleDecision:
    operator: int | None                  # speaker id of the operator (channel index for stereo)
    strength: str                         # high | medium | low | none
    reasons: list[str] = field(default_factory=list)
    scores: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"operator": self.operator, "strength": self.strength, "reasons": self.reasons,
                "scores": {str(k): v for k, v in self.scores.items()}}


def speaker_label(speaker: int, stereo: bool) -> str:
    return f"{speaker + 1}-ci kanal" if stereo else f"Danışan {speaker + 1}"


def decide_roles(texts: dict[int, str], first_start: dict[int, float], durations: dict[int, float],
                 stereo: bool) -> RoleDecision:
    """Which speaker is the operator: engine lexical score + extra operator cues - customer cues + first-speaker bonus.
    Strength: high = margin >= 3 with a greeting/service phrase from the winner; medium = margin >= 1.5; else low."""
    speakers = sorted(texts)
    if len(speakers) < 2:
        return RoleDecision(None, "none", ["Yalnız bir danışan var: operator/müştəri ayrımı edilmir."])
    first = min(speakers, key=lambda s: first_start.get(s, 1e9))
    scores: dict[int, float] = {}
    evidence: dict[int, list[str]] = {}
    for s in speakers:
        text = re.sub(r"\s+", " ", texts[s].lower())
        base = E.roles._operator_score(text, first_start.get(s, 1e9), durations.get(s, 0.0))
        op = _count(text, EXTRA_OPERATOR_CUES)
        cu = _count(text, CUSTOMER_CUES)
        engine_hits = _count(text, E.roles.OPERATOR_CUES)
        we = COMPANY_WE_RE.findall(text)
        score = (base + sum(w * n for _, w, n in op) - sum(w * n for _, w, n in cu) + min(2.4, 0.8 * len(we))
                 + (1.0 if s == first else 0.0))
        scores[s] = round(score, 2)
        evidence[s] = ([c for c, _, _ in engine_hits + op] + we[:1])[:4]
        evidence.setdefault(-1 - s, [c for c, _, _ in cu][:3])
    ranked = sorted(speakers, key=lambda s: (-scores[s], first_start.get(s, 1e9)))
    top, second = ranked[0], ranked[1]
    margin = scores[top] - scores[second]
    winner_text = texts[top].lower()
    has_greeting = any(g in winner_text for g in GREETING_CUES)
    reasons = []
    name = speaker_label(top, stereo)
    if evidence[top]:
        reasons.append(f"{name} operator ifadələri işlətdi: " + ", ".join(f"“{c}”" for c in evidence[top]))
    if evidence.get(-1 - second):
        reasons.append(f"{speaker_label(second, stereo)} müştəri ifadələri işlətdi: "
                       + ", ".join(f"“{c}”" for c in evidence[-1 - second]))
    if top == first:
        reasons.append(f"{name} zəngdə birinci danışdı (adətən operator zəngi qəbul edir).")
    else:
        reasons.append(f"Diqqət: birinci danışan {speaker_label(first, stereo)} oldu, amma ifadələr {name}-i göstərir.")
    if margin >= STRONG_MARGIN and has_greeting:
        strength = "high"
    elif margin >= MEDIUM_MARGIN:
        strength = "medium"
    else:
        strength = "low"
        reasons.append("Sübut zəifdir: rolları yoxlayın.")
    return RoleDecision(top, strength, reasons, scores)


# ---------------------------------------------------------------------------------------------- roles by Claude
# Short or 8 kHz phone clips rarely carry the greeting/service phrases decide_roles() scores: on the owner's real 8 kHz
# gold clips (work/gold-review-representative-v04-private, 12 s each) 25 of 30 decisions were low/none and the
# role-attributed DER was 0.64. Claude reads WHAT is said ("fakturanızın aylığı 47 manatdır" = operator) and labels each
# turn; it decides whenever the cue decision is not "high". AZCALL_DEMO_CLAUDE_ROLES=0 switches it off.
CLAUDE_ROLES_SYSTEM = """You label the speakers of an Azerbaijani customer-service phone call transcript (ASR output, may
contain recognition errors; the turns may be split by pauses, and the speaker numbers come from automatic voice
clustering, which can be wrong). The operator is the company employee: greets, identifies the company, asks for
identification, gives account/tariff/delivery/payment information, explains procedures, thanks for waiting. The customer
asks, describes their problem, gives their own number/name/address, confirms. Label every turn, then say which speaker
number is the operator when the clustering looks consistent with your turn labels (else null)."""
CLAUDE_ROLES_SCHEMA = {"type": "object", "properties": {
    "turns": {"type": "array", "items": {"type": "object", "properties": {
        "i": {"type": "integer"}, "role": {"type": "string", "enum": ["operator", "customer", "unclear"]}},
        "required": ["i", "role"], "additionalProperties": False}},
    "operator_speaker": {"type": ["integer", "null"]},
    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    "reason_az": {"type": "string"}},
    "required": ["turns", "operator_speaker", "confidence", "reason_az"], "additionalProperties": False}


def claude_roles_enabled() -> bool:
    flag = os.environ.get("AZCALL_DEMO_CLAUDE_ROLES", "")
    if flag:
        return flag not in ("0", "false", "no", "off")
    return os.environ.get("AZCALL_DEMO_BRAIN", "") == "claude"


def claude_roles(turns: list[dict]) -> dict | None:
    """{"turns": [{i, role}], "operator_speaker", "confidence", "reason_az"} from Claude, or None without a key."""
    key_file = Path(os.environ.get("AZCALL_ANTHROPIC_KEY_FILE") or Path(os.environ.get(
        "AZCALL_DEMO_DIR", str(Path.home() / "AzCallLocal" / "demo"))) / ".anthropic-key").expanduser()
    if not key_file.is_file():
        return None
    import anthropic  # noqa: PLC0415
    import json  # noqa: PLC0415

    client = anthropic.Anthropic(api_key=key_file.read_text(encoding="utf-8").strip(), timeout=60.0, max_retries=2)
    lines = [f"{i}. [{t['start']:.1f}s] speaker {t['speaker'] if t.get('speaker') is not None else '?'}: {t['text']}"
             for i, t in enumerate(turns) if t.get("text")]
    if not lines:
        return None
    msg = client.messages.create(
        model=os.environ.get("AZCALL_DEMO_ROLES_MODEL", "claude-opus-5-5"), max_tokens=4000, system=CLAUDE_ROLES_SYSTEM,
        messages=[{"role": "user", "content": "\n".join(lines)[:40000]}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": CLAUDE_ROLES_SCHEMA}})
    text = next((b.text for b in msg.content if b.type == "text"), "")
    return json.loads(text) if text else None


# ---------------------------------------------------------------------------------------------- models (lazy, shared)
_lock = threading.Lock()
_models: dict = {}
_last_used = [0.0]


def stt_model():
    with _lock:
        if "stt" not in _models:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            t = time.time()
            _models["stt"] = WhisperModel(STT_MODEL, device=os.environ.get("AZCALL_DEMO_STT_DEVICE", "cpu"), compute_type=STT_COMPUTE, cpu_threads=STT_THREADS)
            log.info("STT model loaded in %.1fs (%s, %s)", time.time() - t, Path(STT_MODEL).name, STT_COMPUTE)
        _last_used[0] = time.time()
        return _models["stt"]


def ecapa():
    with _lock:
        if "ecapa" not in _models:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import torch  # noqa: PLC0415
            from speechbrain.inference.speaker import EncoderClassifier  # noqa: PLC0415

            torch.set_num_threads(4)
            # A complete local copy is loaded directly: speechbrain 1.x still contacts the Hub for a repo id, even offline.
            local = (ECAPA_DIR / "hyperparams.yaml").exists()
            source = str(ECAPA_DIR) if local else "speechbrain/spkrec-ecapa-voxceleb"
            _models["ecapa"] = EncoderClassifier.from_hparams(
                source=source, savedir=str(ECAPA_DIR), run_opts={"device": "cpu"},
                overrides={"pretrained_path": ECAPA_DIR.as_posix()} if local else None)
        _last_used[0] = time.time()
        return _models["ecapa"]


def unload_if_idle(idle_s: float) -> bool:
    """Free the STT/ECAPA models after idle_s without a job (the Mac shares 16 GB with the TTS, LLM and live agent)."""
    with _lock:
        if _models and time.time() - _last_used[0] > idle_s:
            _models.clear()
            gc.collect()
            return True
    return False


# ---------------------------------------------------------------------------------------------- audio
@dataclass
class LoadedAudio:
    kind: str                # stereo | dual_mono | mono
    channels: int
    source_sr: int
    duration: float
    mono: np.ndarray         # float32 16 kHz
    legs: list[np.ndarray]   # float32 16 kHz per channel (stereo only)
    pcm: np.ndarray          # int16 (n, channels) at source rate (for the engine's stereo VAD)
    codec: str


def load_audio(path: str | Path) -> LoadedAudio:
    decoded = E.audio.decode_audio(path)
    samples, sr, ch = decoded.samples, decoded.sample_rate, decoded.channels
    duration = samples.shape[0] / sr
    if duration > MAX_DURATION_S:
        raise ValueError(f"Səs faylı çox uzundur: {duration / 60:.1f} dəq (maksimum {MAX_DURATION_S / 60:.0f} dəq).")
    if duration < 0.3:
        raise ValueError("Səs faylı çox qısadır və ya boşdur.")

    def to16(x: np.ndarray) -> np.ndarray:
        return E.audio.resample_linear(x.astype(np.float32) / 32768.0, sr, SR).astype(np.float32)

    legs: list[np.ndarray] = []
    if ch == 2 and E.diarization.has_separate_stereo_channels(samples):
        kind = "stereo"
        legs = [to16(samples[:, 0]), to16(samples[:, 1])]
    else:
        kind = "dual_mono" if ch == 2 else "mono"
    mono_pcm = samples.astype(np.float32).mean(axis=1)
    return LoadedAudio(kind, ch, sr, duration, to16(mono_pcm), legs, samples, decoded.codec)


# ---------------------------------------------------------------------------------------------- mono fallback diarizer
WIN_S, HOP_S, FRAME_S = 1.5, 0.5, 0.1
# One vs two speakers from the similarity of the two cluster centroids (calibrated 2026-10-14 on the owner's own
# single-speaker clips: 0.53-0.84, and on 2-voice dialogues: -0.003-0.58; short clips overlap): above ONE_SPEAKER_SIM
# -> one speaker; between AMBIGUOUS_SIM and ONE_SPEAKER_SIM -> two speakers shown, but every turn flagged
# ("maybe one person").
TWO_SPEAKER_MAX_CENTROID_SIM = float(os.environ.get("AZCALL_DEMO_ONE_SPK_SIM", 0.65))
AMBIGUOUS_SIM = float(os.environ.get("AZCALL_DEMO_AMBIGUOUS_SIM", 0.45))
UNCERTAIN_MARGIN = float(os.environ.get("AZCALL_DEMO_UNCERTAIN_MARGIN", 0.12))
MIN_CERTAIN_TURN_S = 1.0


def speech_intervals(x: np.ndarray) -> list[tuple[float, float]]:
    """webrtcvad (mode 2) + energy floor, 30 ms frames - the engine's stereo-leg rule applied to one signal."""
    import webrtcvad  # noqa: PLC0415

    frame = SR * 30 // 1000
    n = len(x) // frame
    if n == 0:
        return []
    pcm = np.clip(np.rint(x[: n * frame] * 32767), -32768, 32767).astype("<i2")
    frames = pcm.reshape(n, frame)
    vad = webrtcvad.Vad(2)
    vmask = np.array([vad.is_speech(f.tobytes(), SR) for f in frames], dtype=bool)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-9)
    floor = max(12.0, float(np.percentile(rms, 20)) * 1.8)
    return E.diarization._mask_to_intervals(vmask & (rms >= floor), 0.03)


@dataclass
class MonoDiarization:
    speakers: int
    turns: list[tuple[float, float, int, float]]   # start, end, speaker, confidence (mean |margin|)
    frame_scores: np.ndarray                       # per 0.1 s frame: cos(c0) - cos(c1); nan outside speech
    centroid_similarity: float | None
    note: str = ""
    ambiguous: bool = False


def diarize_sortformer(x: np.ndarray, url: str) -> MonoDiarization | None:
    """Mono diarization by the Sortformer service (tools/demo/diar_server.py, AZCALL_DEMO_DIAR_URL); None when it is
    unreachable (the caller falls back to diarize_mono). Speakers are renumbered 0.. by first appearance."""
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    import soundfile as sf  # noqa: PLC0415

    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
    try:
        req = urllib.request.Request(url.rstrip("/") + "/diarize", buf.getvalue(), {"Content-Type": "audio/wav"})
        out = json.loads(urllib.request.urlopen(req, timeout=300).read())
    except Exception as exc:  # noqa: BLE001 - service down: keep the local ECAPA path
        log.warning("sortformer diarization failed (%s: %s): ECAPA fallback", type(exc).__name__, exc)
        return None
    order: dict[str, int] = {}
    turns = []
    for t in sorted(out.get("turns", []), key=lambda t: (t["start"], t["end"])):
        spk = order.setdefault(str(t["speaker"]), len(order))
        turns.append((float(t["start"]), float(t["end"]), spk, 1.0))
    return MonoDiarization(speakers=max(1, len(order)), turns=turns, frame_scores=np.array([]), centroid_similarity=None,
                           note="Mono zəng: danışanlar NVIDIA Sortformer modeli ilə ayrılıb.")


def _windows(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for s, e in intervals:
        if e - s < 0.4:
            continue
        if e - s <= WIN_S:
            out.append((s, e))
            continue
        t = s
        while t + WIN_S <= e + 1e-6:
            out.append((t, t + WIN_S))
            t += HOP_S
        if out[-1][1] < e - 0.2:
            out.append((e - WIN_S, e))
    return out


def _embed(x: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    import torch  # noqa: PLC0415

    enc = ecapa()
    embs = np.zeros((len(windows), 192), dtype=np.float32)
    full = [i for i, (s, e) in enumerate(windows) if abs((e - s) - WIN_S) < 1e-3]
    rest = [i for i in range(len(windows)) if i not in set(full)]
    with torch.inference_mode():
        for b in range(0, len(full), 8):  # batch 8: larger batches hit a very slow CPU path (measured 1 s/window at 32)
            idx = full[b:b + 8]
            batch = np.stack([x[int(windows[i][0] * SR): int(windows[i][0] * SR) + int(WIN_S * SR)] for i in idx])
            embs[idx] = enc.encode_batch(torch.from_numpy(batch)).squeeze(1).numpy()
        for i in rest:
            s, e = windows[i]
            seg = x[int(s * SR): int(e * SR)]
            embs[i] = enc.encode_batch(torch.from_numpy(seg[None, :])).squeeze(1).numpy()[0]
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    return embs


def diarize_mono(x: np.ndarray, progress=lambda f, msg: None) -> MonoDiarization:
    duration = len(x) / SR
    n_frames = int(np.ceil(duration / FRAME_S))
    intervals = speech_intervals(x)
    windows = _windows(intervals)
    if len(windows) < 4:
        turns = [(s, e, 0, 1.0) for s, e in intervals]
        return MonoDiarization(1, turns, np.full(n_frames, np.nan), None, "Çox az danışıq var: bir danışan kimi göstərilir.")
    progress(0.05, "Danışanların səsi müqayisə olunur")
    embs = _embed(x, windows)
    weights = np.array([e - s for s, e in windows])
    # 2-way clustering: k-means (10 inits) on the unit-length embeddings (average-linkage agglomerative isolated single
    # outlier windows: a real 2-speaker call came out as 1 speaker), then spherical k-means refinements
    from sklearn.cluster import KMeans  # noqa: PLC0415

    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(embs, sample_weight=weights)
    for _ in range(3):
        cents = []
        for k in (0, 1):
            m = labels == k
            c = (embs[m] * weights[m, None]).sum(0) if m.any() else embs.mean(0)
            cents.append(c / (np.linalg.norm(c) + 1e-9))
        sims = embs @ np.stack(cents).T
        labels = np.argmax(sims, axis=1)
    c0, c1 = cents
    centroid_sim = float(c0 @ c1)
    share = min(weights[labels == 0].sum(), weights[labels == 1].sum()) / max(weights.sum(), 1e-9)
    in_speech = np.zeros(n_frames, dtype=bool)
    for s, e in intervals:
        in_speech[int(s / FRAME_S): int(np.ceil(e / FRAME_S))] = True
    if centroid_sim > TWO_SPEAKER_MAX_CENTROID_SIM or share < 0.06:
        turns = [(s, e, 0, 1.0) for s, e in intervals]
        note = "Bir danışan aşkarlandı." if centroid_sim > TWO_SPEAKER_MAX_CENTROID_SIM else \
            "İkinci səs çox azdır: bir danışan kimi göstərilir."
        return MonoDiarization(1, turns, np.where(in_speech, 1.0, np.nan), centroid_sim, note)
    # per-frame score = mean over covering windows of (cos to speaker 0 - cos to speaker 1)
    margin = sims[:, 0] - sims[:, 1]
    acc = np.zeros(n_frames)
    cnt = np.zeros(n_frames)
    for (s, e), m in zip(windows, margin):
        a, b = int(s / FRAME_S), int(np.ceil(e / FRAME_S))
        acc[a:b] += m
        cnt[a:b] += 1
    score = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    score = np.where(in_speech, score, np.nan)
    # speaker 0 = whoever speaks first (stable numbering)
    first = next((i for i in range(n_frames) if in_speech[i] and cnt[i] > 0), None)
    if first is not None and score[first] < 0:
        score = -score
    # runs inside speech -> turns; runs < 0.3 s are absorbed by the neighbour
    lab = np.where(np.isnan(score), -1, (score < 0).astype(int))
    runs: list[list] = []
    i = 0
    while i < n_frames:
        if lab[i] < 0:
            i += 1
            continue
        j = i
        while j < n_frames and lab[j] == lab[i]:
            j += 1
        runs.append([i, j, int(lab[i])])
        i = j
    changed = True
    while changed:
        changed = False
        for k, (a, b, spk) in enumerate(runs):
            if b - a < 3 and len(runs) > 1:
                prev_adj = k > 0 and runs[k - 1][1] == a
                next_adj = k + 1 < len(runs) and runs[k + 1][0] == b
                if prev_adj or next_adj:
                    target = k - 1 if prev_adj and (not next_adj or runs[k - 1][1] - runs[k - 1][0] >=
                                                     runs[k + 1][1] - runs[k + 1][0]) else k + 1
                    runs[k][2] = runs[target][2]
                    changed = True
        merged: list[list] = []
        for r in runs:
            if merged and merged[-1][2] == r[2] and merged[-1][1] == r[0]:
                merged[-1][1] = r[1]
            else:
                merged.append(list(r))
        if len(merged) != len(runs):
            changed = True
        runs = merged
        if not changed:
            break
    turns = []
    for a, b, spk in runs:
        conf = float(np.nanmean(np.abs(score[a:b]))) if b > a else 0.0
        turns.append((round(a * FRAME_S, 2), round(b * FRAME_S, 2), spk, round(conf, 3)))
    ambiguous = centroid_sim >= AMBIGUOUS_SIM
    note = ("İki danışan göstərilir, amma səslər çox oxşardır — bəlkə də bir nəfər danışır. Bütün hissələri yoxlayın."
            if ambiguous else "")
    return MonoDiarization(2, turns, score, centroid_sim, note, ambiguous)


# ---------------------------------------------------------------------------------------------- transcription
def _transcribe(x: np.ndarray, duration: float, progress, lo: float, hi: float, label: str):
    """faster-whisper with VAD (long calls have long silences: no decoding of silence, fewer hallucinations); returns
    engine TranscriptSegments with word timestamps."""
    model = stt_model()
    raw, _info = model.transcribe(x, language="az", beam_size=int(os.environ.get("AZCALL_DEMO_BEAM", 5)),
                                  temperature=0.0, condition_on_previous_text=False, initial_prompt=None,
                                  word_timestamps=True, vad_filter=True,
                                  vad_parameters={"min_silence_duration_ms": 500}, compression_ratio_threshold=2.2)

    def tracked():
        for seg in raw:
            progress(lo + (hi - lo) * min(1.0, seg.end / max(duration, 1e-3)), label)
            yield seg

    return E.transcription.WhisperTranscriber._convert_segments(tracked())


def _make_pass(segments, duration: float):
    M = E.models
    return M.TranscriptPass(name="demo", model=Path(STT_MODEL).name, language="az", language_probability=1.0,
                            audio_duration_sec=duration, speech_duration_sec=duration, elapsed_sec=0.0,
                            segments=segments)


def _group_turns(words, frame_scores: np.ndarray | None, mono: bool, split_pause: float | None = None) -> list[dict]:
    """Consecutive words of one speaker -> a turn. Mono: certainty from the ECAPA frame margin under the words and the
    engine's word attribution; stereo: every turn is certain (its channel). split_pause (mono + Claude roles): also start
    a new turn after a sentence end or a pause of that many seconds, so a voice split that merged both people (8 kHz
    phone audio) still leaves units small enough for per-turn role labels."""
    turns: list[dict] = []
    # by time: a stereo leg decoded with VAD can come back as ONE long segment, so segment order would not interleave
    for w in sorted(words, key=lambda w: (w.start, w.end)):
        if not w.text.strip():
            continue
        spk = w.speaker
        cut = split_pause is not None and turns and (
            w.start - turns[-1]["end"] >= split_pause or turns[-1]["words"][-1].rstrip().endswith((".", "?", "!")))
        if turns and turns[-1]["speaker"] == spk and w.start - turns[-1]["end"] < 2.0 and not cut:
            t = turns[-1]
        else:
            t = {"speaker": spk, "start": w.start, "end": w.end, "words": [], "margins": [], "unassigned": 0}
            turns.append(t)
        t["words"].append(w.text)
        t["end"] = max(t["end"], w.end)
        if w.attribution in ("unassigned_gap", "ambiguous_overlap") or spk is None:
            t["unassigned"] += 1
        if mono and frame_scores is not None and len(frame_scores):
            a = int(w.start / FRAME_S)
            b = max(a + 1, int(np.ceil(w.end / FRAME_S)))
            seg = frame_scores[a:b]
            seg = seg[~np.isnan(seg)] if len(seg) else seg
            t["margins"].append(float(np.mean(np.abs(seg))) if len(seg) else 0.0)
    out = []
    for t in turns:
        text = "".join(t["words"]).strip()
        why = []
        if mono:
            # no ECAPA frame scores (Sortformer turns): the speaker split itself is not marked uncertain
            no_scores = frame_scores is None or not len(frame_scores)
            m = float(np.mean(t["margins"])) if t["margins"] else (1.0 if no_scores else 0.0)
            if t["unassigned"]:
                why.append("bəzi sözlər danışıq hissəsindən kənardadır")
            if m < UNCERTAIN_MARGIN:
                why.append("səs fərqi zəifdir")
            if t["end"] - t["start"] < MIN_CERTAIN_TURN_S and len(text.split()) <= 3:
                why.append("çox qısa replika")
            margin = round(m, 3)
        else:
            margin = None
        out.append({"speaker": t["speaker"], "start": round(t["start"], 2), "end": round(t["end"], 2), "text": text,
                    "speaker_certain": not why, "why": why, "margin": margin})
    return out


def process(path: str | Path, mode: str = "call", progress=lambda f, msg: None) -> dict:
    """mode 'stt': transcript + speaker turns when 2 speakers; mode 'call': + operator/customer roles."""
    t0 = time.time()
    timings: dict[str, float] = {}
    progress(0.02, "Səs faylı oxunur")
    audio = load_audio(path)
    timings["decode_s"] = round(time.time() - t0, 2)
    result: dict = {"audio": {"kind": audio.kind, "channels": audio.channels, "sample_rate": audio.source_sr,
                              "duration_s": round(audio.duration, 2), "codec": audio.codec}}
    if audio.kind == "stereo":
        t = time.time()
        diar = E.diarization._stereo_channel_diarization(audio.pcm, audio.source_sr)
        timings["diarization_s"] = round(time.time() - t, 2)
        segments = []
        active = [s for s, d in diar.speaker_durations_sec.items() if d > 0.3]
        for ch, leg in enumerate(audio.legs):
            lo, hi = 0.08 + 0.85 * ch / 2, 0.08 + 0.85 * (ch + 1) / 2
            t = time.time()
            segs = _transcribe(leg, audio.duration, progress, lo, hi, f"Mətn çıxarılır ({ch + 1}-ci kanal)")
            timings[f"stt_ch{ch + 1}_s"] = round(time.time() - t, 2)
            E.transcription.WhisperTranscriber._set_speaker(segs, ch)
            segments.extend(segs)
        segments.sort(key=lambda s: (s.start, s.end))
        tp = _make_pass(segments, audio.duration)
        E.roles.assign_speakers(tp, diar)
        turns = _group_turns(tp.words, None, mono=False)
        n_speakers = len([s for s in active if any(t["speaker"] == s for t in turns)]) or len(active)
        frame_scores = None
        diar_note = "Stereo zəng: hər danışan öz kanalındadır, kim nə dedi dəqiqdir."
    else:
        t = time.time()
        md = None
        if os.environ.get("AZCALL_DEMO_DIAR_URL"):  # Sortformer on the GPU (8 kHz phone audio: ECAPA merges people)
            progress(0.1, "Danışanlar ayrılır")
            md = diarize_sortformer(audio.mono, os.environ["AZCALL_DEMO_DIAR_URL"])
        if md is None:
            md = diarize_mono(audio.mono, progress)
        timings["diarization_s"] = round(time.time() - t, 2)
        M = E.models
        diar = M.DiarizationResult(
            sample_rate_hz=SR, turns=[M.SpeakerTurn(s, e, spk) for s, e, spk, _ in md.turns],
            speaker_durations_sec={k: round(sum(e - s for s, e, spk, _ in md.turns if spk == k), 2)
                                   for k in range(md.speakers)},
            overlap_intervals=[], overlap_duration_sec=0.0, strategy="local_ecapa")
        t = time.time()
        segments = _transcribe(audio.mono, audio.duration, progress, 0.25, 0.93, "Mətn çıxarılır")
        timings["stt_s"] = round(time.time() - t, 2)
        tp = _make_pass(segments, audio.duration)
        E.roles.assign_speakers(tp, diar)
        frame_scores = md.frame_scores
        # optional finer turns for per-turn Claude roles (AZCALL_DEMO_SPLIT_PAUSE_S, e.g. 0.4): on the owner's 8 kHz gold
        # packets it helped one (DER 0.266 -> 0.235) and hurt the other (0.268 -> 0.287), so it is off by default
        split = os.environ.get("AZCALL_DEMO_SPLIT_PAUSE_S", "")
        fine = mode == "call" and claude_roles_enabled() and bool(split)
        turns = _group_turns(tp.words, frame_scores if md.speakers > 1 else None, mono=md.speakers > 1,
                             split_pause=float(split) if fine else None)
        if md.ambiguous:
            for tr in turns:
                tr["speaker_certain"] = False
                tr["why"].insert(0, "səslər çox oxşardır, bəlkə də bir nəfərdir")
        n_speakers = md.speakers
        diar_note = md.note or ("Mono zəng: danışanlar səs xüsusiyyətinə görə ayrılıb. Sarı ilə işarələnən hissələrdə "
                                "kimin danışdığı dəqiq deyil.")
        result["diarization"] = {"method": "local_ecapa", "centroid_similarity": md.centroid_similarity,
                                 "ambiguous": md.ambiguous}
    progress(0.95, "Rollar təyin olunur" if mode == "call" else "Nəticə hazırlanır")
    texts: dict[int, str] = {}
    first: dict[int, float] = {}
    for tr in turns:
        if tr["speaker"] is None:
            continue
        texts[tr["speaker"]] = texts.get(tr["speaker"], "") + " " + tr["text"]
        first.setdefault(tr["speaker"], tr["start"])
    if n_speakers < 2:
        for tr in turns:
            tr["speaker"] = 0 if tr["speaker"] is None else tr["speaker"]
    result.update({"speakers": n_speakers, "turns": turns, "diarization_note": diar_note,
                   "text": " ".join(t["text"] for t in turns).strip()})
    if mode == "call":
        decision = decide_roles(texts, first, diar.speaker_durations_sec, stereo=audio.kind == "stereo") \
            if n_speakers >= 2 else RoleDecision(None, "none", ["Yalnız bir danışan aşkarlandı: rollar təyin edilmir."])
        per_turn: dict[int, str] = {}
        if decision.strength != "high" and claude_roles_enabled():
            t = time.time()
            try:
                cl = claude_roles(turns)
            except Exception as exc:  # noqa: BLE001 - no network / quota: keep the cue decision
                log.warning("claude roles failed: %s: %s", type(exc).__name__, exc)
                cl = None
            timings["roles_llm_s"] = round(time.time() - t, 2)
            if cl:
                per_turn = {int(x["i"]): x["role"] for x in cl.get("turns", []) if x.get("role") in ("operator", "customer")}
                op = cl.get("operator_speaker")
                known = {tr["speaker"] for tr in turns if tr["speaker"] is not None}
                reason = "Claude zəngin məzmununa görə: " + str(cl.get("reason_az", ""))[:300]
                # AZCALL_DEMO_CLAUDE_ROLES_MODE=turn: always per-turn labels (ignore the voice split)
                # mono default "turn": per-turn labels from the content beat the 8 kHz voice split (owner's gold clips:
                # role-attributed DER 0.27 vs 0.30 speaker-level, both packets); stereo channels are exact -> speaker level
                if n_speakers >= 2 and op in known and (audio.kind == "stereo" or os.environ.get(
                        "AZCALL_DEMO_CLAUDE_ROLES_MODE", "turn") != "turn"):
                    decision = RoleDecision(op, cl.get("confidence", "medium"), [reason] + decision.reasons[:2], decision.scores)
                    per_turn = {}  # the speaker split is consistent: roles follow the speakers
                else:  # one detected voice (or a split Claude does not trust): roles per turn from the content
                    decision = RoleDecision(None, "turn" if per_turn else decision.strength, [reason], decision.scores)
        result["roles"] = decision.to_dict()
        for i, tr in enumerate(turns):
            if i in per_turn:
                tr["role"] = per_turn[i]
            elif decision.operator is None or tr["speaker"] is None:
                tr["role"] = None
            else:
                tr["role"] = "operator" if tr["speaker"] == decision.operator else "customer"
            # a role is shown as certain only when both the speaker and the role decision are solid
            tr["role_certain"] = bool(tr["role"]) and tr["speaker_certain"] and decision.strength == "high"
    timings["total_s"] = round(time.time() - t0, 2)
    result["timings"] = timings
    progress(1.0, "Hazırdır")
    return result
