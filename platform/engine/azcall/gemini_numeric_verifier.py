from __future__ import annotations

"""Acoustic-only Gemini verifier for Azerbaijani numeric expressions."""

import json
import hashlib
import re
import time
from pathlib import Path
from typing import Callable

from .audio import AudioInspector
from .gemini_transcribe import content_id


DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_PROMPT_VERSION = "az-verbatim-digits-v1"
DEFAULT_AUDIO_TRANSPORT = "inline"
INLINE_AUDIO_LIMIT_BYTES = 20 * 1024 * 1024

PROMPTS = {
    "az-verbatim-digits-v1": """Listen to the complete Azerbaijani call-centre audio.
Return every number expression that is actually audible, in chronological order.
Include phone numbers, amounts, dates, times, durations, counts, and number words
inside ordinary phrases. Convert spoken Azerbaijani numbers to digits. Keep the
digits of one continuous expression together, but do not merge expressions that
are separated by non-number words. Preserve leading zeroes. Do not transcribe
ordinary words, infer missing digits, correct business facts, or use world
knowledge. If no number is audible, return an empty list. Return only the
requested JSON.

Examples: "qırx beş manat iyirmi beş qəpik" -> ["45", "25"];
"sıfır beş bir, üç yüz yetmiş yeddi" -> ["051", "377"].
""",
    "az-candidate-adjudication-v2": """Listen to the complete Azerbaijani call-centre audio.
Two untrusted systems proposed numeric sequences for the same recording. Return
every number expression that is actually audible, in chronological order.
Use the candidates only as uncertain hypotheses: reject, add, or change digits
whenever the audio requires it. Include phone numbers, amounts, dates, times,
durations, counts, and number words inside ordinary phrases. Convert spoken
Azerbaijani numbers to digits and preserve leading zeroes. Keep the digits of
one continuous expression together, but do not merge expressions separated by
non-number words. Do not infer missing digits or transcribe ordinary words.
If no number is audible, return an empty list. Return only the requested JSON.
""",
}


def response_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "digit_groups": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["digit_groups"],
        "additionalProperties": False,
    }


def _parse_digit_groups(raw: str, *, maximum_digits: int) -> list[str]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini numeric verifier returned invalid JSON") from error
    groups = payload.get("digit_groups") if isinstance(payload, dict) else None
    if not isinstance(groups, list):
        raise ValueError("Gemini numeric verifier response has no digit_groups")
    rendered: list[str] = []
    for group in groups:
        value = str(group).strip().replace(" ", "")
        if not re.fullmatch(r"\d+", value):
            raise ValueError("Gemini numeric verifier returned a non-digit group")
        rendered.append(value)
    if len(rendered) > 64 or sum(map(len, rendered)) > maximum_digits:
        raise ValueError("Gemini numeric verifier exceeded the transcript-density gate")
    return rendered


def candidate_metadata(candidate_texts: tuple[str, str]) -> dict:
    from .evaluation import evaluation_words, numeric_entities

    sequences = [
        [token.removeprefix("num:") for token in numeric_entities(evaluation_words(text))]
        for text in candidate_texts
    ]
    rendered = json.dumps(sequences, ensure_ascii=False, separators=(",", ":"))
    return {
        "digit_sequences": sequences,
        "fingerprint": hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16],
    }


def build_prompt(
    *,
    prompt_version: str,
    candidate_texts: tuple[str, str] | None = None,
) -> tuple[str, dict | None]:
    try:
        prompt = PROMPTS[prompt_version]
    except KeyError as error:
        raise ValueError(f"Unknown Gemini numeric prompt: {prompt_version}") from error
    if prompt_version == "az-candidate-adjudication-v2" and candidate_texts is None:
        raise ValueError("Candidate-aware Gemini numeric prompt requires two transcripts")
    if candidate_texts is None:
        return prompt, None
    metadata = candidate_metadata(candidate_texts)
    return (
        prompt
        + "\n\nCANDIDATE A digit sequence:\n"
        + json.dumps(metadata["digit_sequences"][0])
        + "\n\nCANDIDATE B digit sequence:\n"
        + json.dumps(metadata["digit_sequences"][1]),
        metadata,
    )


def verify(
    *,
    audio_path: str | Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    audio_transport: str = DEFAULT_AUDIO_TRANSPORT,
    timeout_sec: float = 120.0,
    candidate_texts: tuple[str, str] | None = None,
    client_factory: Callable | None = None,
) -> dict:
    if not api_key:
        raise ValueError("Gemini API key is required")
    prompt, candidates = build_prompt(
        prompt_version=prompt_version,
        candidate_texts=candidate_texts,
    )
    if audio_transport not in {"files", "inline"}:
        raise ValueError("Gemini numeric audio transport must be files or inline")
    if timeout_sec <= 0:
        raise ValueError("Gemini numeric verifier timeout must be positive")
    path = Path(audio_path)
    if audio_transport == "inline" and path.stat().st_size > INLINE_AUDIO_LIMIT_BYTES:
        raise ValueError("Inline Gemini audio exceeds the 20 MB request limit")

    profile = AudioInspector().inspect(path)
    source_id = content_id(path)
    maximum_digits = max(48, round(profile.duration_sec * 4))
    from google.genai import types

    if client_factory is None:
        from google import genai

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=round(timeout_sec * 1000)),
        )
    else:
        client = client_factory(api_key=api_key)
    uploaded = None
    started = time.time()
    try:
        if audio_transport == "inline":
            audio_content = types.Part.from_bytes(
                data=path.read_bytes(), mime_type="audio/wav"
            )
        else:
            uploaded = client.files.upload(file=path)
            audio_content = uploaded
        response = client.models.generate_content(
            model=model,
            contents=[audio_content, prompt],
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=round(timeout_sec * 1000)),
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=response_schema(),
            ),
        )
        digit_groups = _parse_digit_groups(
            str(response.text or ""), maximum_digits=maximum_digits
        )
        digits = "".join(digit_groups)
        return {
            "schema_version": 1,
            "benchmark_type": "acoustic_numeric_verifier",
            "source_id": source_id,
            "provider": "google_gemini_api",
            "model": model,
            "model_family": "google-gemini-numeric-verifier",
            "prompt_version": prompt_version,
            "candidate_evidence": candidates,
            "audio_transport": audio_transport,
            "audio_duration_sec": profile.duration_sec,
            "digit_groups": digit_groups,
            "digit_count": len(digits),
            "numeric_entities": [f"num:{digit}" for digit in digits],
            "text": " ".join(digit_groups),
            "elapsed_sec": round(time.time() - started, 3),
            "accuracy_status": "awaiting_owner_gold_numeric_evaluation",
            "production_eligible": False,
        }
    finally:
        try:
            if uploaded is not None:
                client.files.delete(name=uploaded.name)
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
