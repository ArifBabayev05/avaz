"""Generative error correction for engine results: fuse several ASR hypotheses with an Azure LLM.

The primary pass keeps word timings, speakers and roles. Extra hypotheses come from additional local
CTranslate2 checkpoints (AZCALL_FUSION_MODELS, comma-separated dirs) and Azure OpenAI transcription
deployments (AZCALL_FUSION_AZURE_STT). An Azure chat deployment (AZCALL_FUSION_LLM) writes the most
likely verbatim transcript; it is aligned back onto the primary words so timings and roles survive.
On any failure the result is returned unchanged. With AZCALL_LLM_BASE_URL set, the LLM is a local
OpenAI-compatible server instead of Azure (AZCALL_FUSION_LLM is then the local model id).

Measured on Gold targeted v05: soup model alone 61.5% words, 6-hypothesis fusion 67.7%.
"""
from __future__ import annotations

import json
import logging
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import certifi

from .azure_openai_stt import transcribe as azure_transcribe

LOGGER = logging.getLogger(__name__)
TLS = ssl.create_default_context(cafile=certifi.where())
SYSTEM = (
    "You fix speech-recognition output for Azerbaijani (North Azerbaijani, Latin script) phone calls "
    "to a call center (operator and customer, 8 kHz phone line, overlapping speech, Baku colloquial "
    "speech, Russian loanwords). You receive several independent recognizer hypotheses of the SAME "
    "audio. Write the single most likely exact verbatim transcript of what was said.\n"
    "Rules:\n"
    "- Base every word on the hypotheses. Prefer words that several hypotheses agree on. Where they "
    "disagree, choose the variant that is a real Azerbaijani word and fits the dialogue; you may fix an "
    "obvious misspelling of a real word (e.g. 'naranat' -> 'narahat') only if hypotheses support that word.\n"
    "- Never add content that no hypothesis contains, never summarise, never translate, never drop "
    "repetitions, fillers or false starts (bəli bəli, hə, alo, e...).\n"
    "- Keep colloquial forms as spoken (eləyirəm, deyirəm, bilmirəm) instead of normalising to literary forms.\n"
    "- Numbers: write them as digits (050 123 45 67, 45 manat 25 qəpik) when a hypothesis spells them out.\n"
    "Return only the transcript text, no labels or commentary."
)


def _token(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _chat(deployment: str, user: str, effort: str | None) -> str:
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    local_base = os.environ.get("AZCALL_LLM_BASE_URL", "").strip()
    if local_base:
        # Any OpenAI-compatible server (e.g. mlx_lm.server on the host): no Azure needed.
        body.update({"model": deployment, "max_tokens": 800, "temperature": 0.0})
        request = urllib.request.Request(
            f"{local_base.rstrip('/')}/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
            method="POST", headers={"Content-Type": "application/json"})
        context = None
    else:
        if effort:
            body["reasoning_effort"] = effort
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        request = urllib.request.Request(
            f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=2025-04-01-preview",
            data=json.dumps(body, ensure_ascii=False).encode(), method="POST",
            headers={"api-key": os.environ["AZURE_OPENAI_API_KEY"], "Content-Type": "application/json"})
        context = TLS
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=600, context=context) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"].strip()
                return re.sub(r"(?s)<think>.*?</think>", "", text).strip()
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def realign(words: list[dict], fused_text: str) -> list[dict]:
    """Map fused tokens onto primary words, keeping timing/speaker/role of the matched region."""
    fused = fused_text.split()
    if not words or not fused:
        return words
    a = [_token(w["text"]) for w in words]
    b = [_token(t) for t in fused]
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                out.append({**words[i], "text": " " + fused[j]})
        elif tag in ("replace", "insert"):
            # Spread the new tokens across the time span of the replaced words (or the gap).
            if i2 > i1:
                span = words[i1:i2]
            else:
                anchor = words[i1 - 1] if i1 > 0 else words[0]
                span = [anchor]
            start, end = span[0]["start"], span[-1]["end"]
            step = max((end - start) / (j2 - j1), 0.01)
            for k, j in enumerate(range(j1, j2)):
                template = span[min(k * len(span) // (j2 - j1), len(span) - 1)]
                out.append({**template, "text": " " + fused[j],
                            "start": round(start + k * step, 3), "end": round(start + (k + 1) * step, 3),
                            "probability": None, "attribution": "llm_fusion"})
        # "delete": primary words the LLM rejected are dropped.
    return out


class FusionEnhancer:
    def __init__(self) -> None:
        self.local_dirs = [d.strip() for d in os.environ.get("AZCALL_FUSION_MODELS", "").split(",") if d.strip()]
        self.azure_stt = [d.strip() for d in os.environ.get("AZCALL_FUSION_AZURE_STT", "").split(",") if d.strip()]
        self.llm = os.environ.get("AZCALL_FUSION_LLM", "gpt-5.6-sol")
        self.effort = os.environ.get("AZCALL_FUSION_EFFORT", "high") or None
        self.compute_type = os.environ.get("AZCALL_COMPUTE_TYPE", "float32")
        self._models = None

    def _local_models(self):
        if self._models is None:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            threads = max(1, (os.cpu_count() or 4) // max(1, len(self.local_dirs)))
            self._models = [WhisperModel(d, device="cpu", compute_type=self.compute_type, cpu_threads=threads)
                            for d in self.local_dirs]
        return self._models

    def _hypotheses(self, audio_path: Path) -> list[str]:
        # Job inputs are stored without a usable extension and in any container/codec, so decode once to
        # 16 kHz mono: local models take the array, Azure gets a real .wav upload.
        import tempfile  # noqa: PLC0415

        import numpy as np  # noqa: PLC0415
        import soundfile as sf  # noqa: PLC0415

        from .audio import load_pcm16_mono, resample_swr  # noqa: PLC0415

        pcm, rate = load_pcm16_mono(audio_path)
        audio = np.asarray(resample_swr(pcm.astype(np.float32), rate, 16000), dtype=np.float32) / 32768.0
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, audio, 16000, subtype="PCM_16")

        def local(model) -> str:
            segments, _ = model.transcribe(audio, language="az", beam_size=5,
                                           compression_ratio_threshold=2.2, condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments)

        def azure(deployment: str) -> str:
            response, _ = azure_transcribe(audio_path=Path(tmp.name), endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                                           api_key=os.environ["AZURE_OPENAI_API_KEY"], deployment=deployment,
                                           timeout_sec=240)
            return str(response.get("text", ""))

        jobs = [(local, m) for m in self._local_models()] + [(azure, d) for d in self.azure_stt]
        try:
            with ThreadPoolExecutor(len(jobs) or 1) as pool:
                futures = [pool.submit(fn, arg) for fn, arg in jobs]
                texts = []
                for future in futures:
                    try:
                        texts.append(future.result())
                    except Exception as error:  # a failing hypothesis source must not fail the job
                        LOGGER.warning("Fusion hypothesis failed error=%s detail=%s", type(error).__name__, str(error)[:200])
        finally:
            os.unlink(tmp.name)
        return [t for t in texts if t.strip()]

    def _fuse(self, words: list[dict], audio_path: Path) -> tuple[list[dict], int]:
        primary = " ".join(w["text"].strip() for w in words)
        if not primary:
            return words, 0
        hypotheses = [primary] + self._hypotheses(audio_path)
        user = "Hypotheses:\n" + "\n".join(f"{chr(65 + i)}: {h}" for i, h in enumerate(hypotheses))
        return realign(words, _chat(self.llm, user, self.effort)), len(hypotheses)

    def __call__(self, audio_path: Path, result: dict) -> dict:
        try:
            segments = result.get("transcript", {}).get("segments", [])
            words = [{**w, "_seg": index} for index, s in enumerate(segments) for w in (s.get("words") or [])]
            if not words:
                return result
            if result.get("diarization", {}).get("strategy") == "stereo_channels":
                # Fuse each PBX channel on its own audio so one speaker's words never leak into the other.
                import tempfile  # noqa: PLC0415

                import soundfile as sf  # noqa: PLC0415

                audio, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
                new_words, count = [], 0
                with tempfile.TemporaryDirectory() as tmp:
                    for channel in range(min(2, audio.shape[1])):
                        channel_path = Path(tmp) / f"ch{channel}.wav"
                        sf.write(channel_path, audio[:, channel], rate)
                        fused, count = self._fuse([w for w in words if w.get("speaker") == channel], channel_path)
                        new_words.extend(fused)
                new_words.sort(key=lambda w: w["start"])
            else:
                new_words, count = self._fuse(words, Path(audio_path))
            # Rebuild one segment per original segment: every fused word inherits the segment of the
            # primary word it was aligned to (_seg), so segment order and speaker grouping survive even
            # when a segment mixes speakers or the LLM inserted words. Text is recomputed from the words.
            by_segment: dict[int, list[dict]] = {}
            for w in new_words:
                by_segment.setdefault(w.get("_seg", 0), []).append(w)
            rebuilt = []
            for index, segment in enumerate(segments):
                inside = sorted(by_segment.get(index, []), key=lambda w: w["start"])
                for w in inside:
                    w.pop("_seg", None)
                if inside:
                    rebuilt.append({**segment, "words": inside,
                                    "start": min(segment["start"], inside[0]["start"]),
                                    "end": max(segment["end"], inside[-1]["end"]),
                                    "text": " ".join(w["text"].strip() for w in inside)})
            result["transcript"]["segments"] = rebuilt or segments
            result["llm_fusion"] = {"applied": True, "hypotheses": count, "llm": self.llm,
                                    "primary_words": len(words), "fused_words": len(new_words)}
        except Exception as error:
            LOGGER.warning("LLM fusion skipped error=%s", type(error).__name__)
            result["llm_fusion"] = {"applied": False, "error": type(error).__name__}
        return result
