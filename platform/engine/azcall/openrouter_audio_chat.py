from __future__ import annotations

import base64
import json
import re
import ssl
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import requests
import certifi

from .audio import AudioInspector
from .openrouter_stt import load_completed_result
from .quality import normalized_words
from .stt_benchmark import file_source_id


OPENROUTER_AUDIO_MODELS_URL = (
    "https://openrouter.ai/api/v1/models?input_modalities=audio&output_modalities=text"
)
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())

DEFAULT_DOMAIN_TERMS = (
    "Kontakt Home",
    "Kontakt Çağrı Mərkəzi",
    "Kapital Bank",
    "Birbank",
    "Samsung Galaxy",
    "Xiaomi",
    "iPhone",
    "hissəli satış",
    "kredit müqaviləsi",
    "müştəri kodu",
    "hesab nömrəsi",
    "ödəniş",
    "kampaniya",
    "filial",
    "zəmanət",
)

SYSTEM_PROMPT = (
    "You are a forensic speech-to-text engine. Transcribe the supplied audio "
    "verbatim. Preserve the original language, wording, names, product names, "
    "numbers, dates, fillers, repetitions, false starts, and code-switching. "
    "Do not translate, summarize, normalize, explain, or silently repair grammar. "
    "Do not invent inaudible words. Return only the transcript as plain text, "
    "without speaker labels, timestamps, headings, or commentary."
)

USER_PROMPT = (
    "This is an 8 kHz Azerbaijani call-center recording that may contain Russian "
    "IVR speech and overlapping speakers. Write every audible word exactly as "
    "spoken. Accuracy of words, names, phone-number digits, and dates is the only "
    "priority. If a short passage is truly unintelligible, write [anlaşılmır] "
    "instead of guessing. Output only the transcript."
)

ROLE_AWARE_SYSTEM_PROMPT = (
    "You are a forensic Azerbaijani call-center transcription and speaker-role "
    "engine. Transcribe every audible word verbatim and assign each utterance to "
    "operator, customer, system, or unknown. The operator represents the company; "
    "the customer receives the call or service. Preserve repetitions, fillers, "
    "numbers, names, and code-switching. Never infer inaudible words. Return only "
    "valid JSON with this shape: {\"segments\":[{\"role\":\"operator\","
    "\"text\":\"...\",\"overlap\":false}]}."
)

ROLE_AWARE_USER_PROMPT = (
    "This is an 8 kHz mono Azerbaijani call-center recording and speakers may talk "
    "at the same time. Split the transcript whenever the speaker changes. During "
    "simultaneous speech, emit one segment for each audible speaker and set overlap "
    "to true on both. Treat recorded IVR or robot prompts as system. Use unknown "
    "only when the role cannot be resolved from the full conversation. Do not add "
    "timestamps, explanations, Markdown, or words that are not audible."
)

CANDIDATE_ASSISTED_SYSTEM_PROMPT = (
    ROLE_AWARE_SYSTEM_PROMPT
    + " You will also receive untrusted drafts from other speech recognizers. "
    "Listen to the audio independently. Use a draft only when the audio supports "
    "it; never majority-vote, merge incompatible phrases, or copy text that is "
    "outside the supplied audio."
)

CANDIDATE_ASSISTED_USER_PROMPT = (
    ROLE_AWARE_USER_PROMPT
    + " Resolve draft disagreements by what is actually audible. Exact words, "
    "numbers, names, repetitions, overlap, and speaker roles have priority."
)

ROLE_AWARE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "azcall_role_transcript",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "segments": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {
                                "type": "string",
                                "enum": [
                                    "operator",
                                    "customer",
                                    "system",
                                    "unknown",
                                ],
                            },
                            "text": {"type": "string", "minLength": 1},
                            "overlap": {"type": "boolean"},
                        },
                        "required": ["role", "text", "overlap"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["segments"],
            "additionalProperties": False,
        },
    },
}


class ProviderContentFilteredError(RuntimeError):
    """Raised when a provider returns an explicit safety-filter abstention."""


def _safe_model_dir(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", model).strip("_")


def _term_key(value: str) -> str:
    folded = unicodedata.normalize("NFKC", value).casefold()
    return unicodedata.normalize("NFC", folded.replace("i\u0307", "i"))


def normalize_domain_terms(terms: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        value = " ".join(str(raw).strip().split())
        if not value:
            continue
        if len(value) > 80:
            raise ValueError("Domain terms must be at most 80 characters")
        key = _term_key(value)
        if key not in seen:
            normalized.append(value)
            seen.add(key)
    if len(normalized) > 30:
        raise ValueError("Domain context cannot contain more than 30 terms")
    return normalized


def _with_domain_context(prompt: str, terms: list[str]) -> str:
    if not terms:
        return prompt
    rendered = ", ".join(terms)
    return (
        f"{prompt}\n\nPossible domain terms: {rendered}. Use a listed term only "
        "when its pronunciation is supported by the audio; never insert a term "
        "solely because it appears in this list."
    )


def discover_audio_models(timeout_sec: float = 30.0) -> list[dict]:
    request = urllib.request.Request(
        OPENROUTER_AUDIO_MODELS_URL,
        headers={"Accept": "application/json", "User-Agent": "AzCall/0.5"},
    )
    with urllib.request.urlopen(
        request,
        timeout=timeout_sec,
        context=OPENROUTER_TLS_CONTEXT,
    ) as response:
        payload = json.loads(response.read().decode("utf-8"))
    models: list[dict] = []
    for raw in payload.get("data", []):
        architecture = raw.get("architecture", {})
        input_modalities = architecture.get("input_modalities", [])
        output_modalities = architecture.get("output_modalities", [])
        if "audio" not in input_modalities or "text" not in output_modalities:
            continue
        model_id = str(raw["id"])
        if model_id.endswith(":batch") or model_id.startswith("openrouter/"):
            continue
        models.append(
            {
                "id": model_id,
                "name": str(raw.get("name", model_id)),
                "created": raw.get("created"),
                "pricing": raw.get("pricing", {}),
                "input_modalities": input_modalities,
                "output_modalities": output_modalities,
            }
        )
    return sorted(
        models,
        key=lambda item: (int(item.get("created") or 0), item["id"]),
        reverse=True,
    )


def build_payload(
    *,
    audio_path: str | Path,
    model: str,
    max_tokens: int = 4096,
    role_aware: bool = False,
    candidate_transcripts: list[dict] | None = None,
    domain_terms: Iterable[str] = (),
) -> dict:
    audio = Path(audio_path)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    candidates = candidate_transcripts or []
    if candidates and not role_aware:
        raise ValueError("Candidate-assisted audio transcription must be role-aware")
    terms = normalize_domain_terms(domain_terms)
    user_prompt = ROLE_AWARE_USER_PROMPT if role_aware else USER_PROMPT
    system_prompt = ROLE_AWARE_SYSTEM_PROMPT if role_aware else SYSTEM_PROMPT
    if candidates:
        system_prompt = CANDIDATE_ASSISTED_SYSTEM_PROMPT
        drafts = "\n\n".join(
            f"DRAFT {index} ({str(item.get('model', 'unknown'))[:100]}):\n"
            f"{str(item.get('text', '')).strip()[:12000]}"
            for index, item in enumerate(candidates, start=1)
            if str(item.get("text", "")).strip()
        )
        user_prompt = f"{CANDIDATE_ASSISTED_USER_PROMPT}\n\n{drafts}"
    user_prompt = _with_domain_context(user_prompt, terms)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(audio.read_bytes()).decode("ascii"),
                            "format": audio.suffix.lower().lstrip(".") or "wav",
                        },
                    },
                ],
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
    }
    if role_aware:
        payload["response_format"] = ROLE_AWARE_RESPONSE_FORMAT
        payload["plugins"] = [{"id": "response-healing"}]
    return payload


def extract_response_text(body: dict) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenRouter audio response has no choices")
    content = choices[0].get("message", {}).get("content")
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        chunks = [
            str(item.get("text", "")).strip()
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
        ]
        text = "\n".join(chunk for chunk in chunks if chunk).strip()
    else:
        text = ""
    if not text:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason = str(choice.get("finish_reason") or "").lower()
        native_finish_reason = str(
            choice.get("native_finish_reason") or ""
        ).lower()
        if finish_reason == "content_filter" or native_finish_reason == "safety":
            raise ProviderContentFilteredError(
                "OpenRouter audio response was content filtered by the "
                "provider safety policy"
            )
        raise ValueError("OpenRouter audio response has no transcript text")
    return text


def parse_role_aware_response(text: str, *, duration_sec: float) -> list[dict]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.I)
        candidate = re.sub(r"\s*```$", "", candidate)
    object_start = candidate.find("{")
    object_end = candidate.rfind("}")
    if object_start >= 0 and object_end > object_start:
        candidate = candidate[object_start : object_end + 1]
    payload = json.loads(candidate)
    raw_segments = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("Role-aware audio response has no segments")

    cleaned: list[dict] = []
    for raw in raw_segments:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role", "unknown")).strip().lower()
        if role not in {"operator", "customer", "system", "unknown"}:
            role = "unknown"
        segment_text = str(raw.get("text", "")).strip()
        if not segment_text:
            continue
        cleaned.append(
            {
                "role": role,
                "text": segment_text,
                "overlap": bool(raw.get("overlap", False)),
            }
        )
    if not cleaned:
        raise ValueError("Role-aware audio response has no usable segments")

    weights = [max(1, len(normalized_words(segment["text"]))) for segment in cleaned]
    total_weight = sum(weights)
    cursor = 0.0
    rendered: list[dict] = []
    for segment, weight in zip(cleaned, weights):
        end = min(duration_sec, cursor + duration_sec * weight / total_weight)
        rendered.append(
            {
                "start": round(cursor, 3),
                "end": round(end, 3),
                **segment,
                "words": [],
                "timing_source": "synthetic_not_for_diarization",
            }
        )
        cursor = end
    rendered[-1]["end"] = round(duration_sec, 3)
    return rendered


def transcribe(
    *,
    audio_path: str | Path,
    model: str,
    api_key: str,
    timeout_sec: float = 240.0,
    max_tokens: int = 4096,
    role_aware: bool = False,
    candidate_transcripts: list[dict] | None = None,
    domain_terms: Iterable[str] = (),
) -> tuple[dict, str, float]:
    payload = build_payload(
        audio_path=audio_path,
        model=model,
        max_tokens=max_tokens,
        role_aware=role_aware,
        candidate_transcripts=candidate_transcripts,
        domain_terms=domain_terms,
    )
    headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AzCall/0.5",
        }
    started = time.time()
    try:
        response = requests.post(
            OPENROUTER_CHAT_URL,
            json=payload,
            headers=headers,
            timeout=(30.0, timeout_sec),
        )
    except requests.RequestException:
        raise
    if not response.ok:
        detail = response.text[:2000]
        raise RuntimeError(
            f"OpenRouter audio chat HTTP {response.status_code}: {detail}"
        )
    body = response.json()
    text = extract_response_text(body)
    return body, text, time.time() - started


def run_models(
    *,
    audio_path: str | Path,
    models: list[str],
    output_dir: str | Path,
    api_key: str,
    timeout_sec: float = 240.0,
    max_tokens: int = 4096,
    role_aware: bool = False,
    domain_terms: Iterable[str] = (),
) -> dict:
    if not models:
        raise ValueError("At least one OpenRouter audio model is required")
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    source_id = file_source_id(audio)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    terms = normalize_domain_terms(domain_terms)

    for index, model in enumerate(models, start=1):
        destination = root / f"{_safe_model_dir(model)}.json"
        stored = load_completed_result(destination)
        if (
            stored is not None
            and stored.get("source_id") == source_id
            and stored.get("model") == model
            and bool(stored.get("summary", {}).get("role_aware", False))
            == role_aware
            and list(stored.get("domain_context_terms") or []) == terms
        ):
            rows.append(stored["summary"])
            print(f"[{index}/{len(models)}] {model}: cached", flush=True)
            continue
        try:
            response, text, elapsed = transcribe(
                audio_path=audio,
                model=model,
                api_key=api_key,
                timeout_sec=timeout_sec,
                max_tokens=max_tokens,
                role_aware=role_aware,
                domain_terms=terms,
            )
            usage = response.get("usage", {})
            segments = (
                parse_role_aware_response(text, duration_sec=profile.duration_sec)
                if role_aware
                else [
                    {
                        "start": 0.0,
                        "end": profile.duration_sec,
                        "text": text,
                        "words": [],
                        "role": "unknown",
                    }
                ]
            )
            result = {
                "schema_version": 1,
                "benchmark_type": "openrouter_audio_chat_text_only",
                "source_id": source_id,
                "provider": "openrouter",
                "model": model,
                "language_hint": "az",
                "domain_context_terms": terms,
                "audio": asdict(profile),
                "transcript": {
                    "audio_duration_sec": profile.duration_sec,
                    "elapsed_sec": round(elapsed, 3),
                    "real_time_factor": round(
                        elapsed / max(profile.duration_sec, 1e-9), 4
                    ),
                    "segments": segments,
                },
                "usage": usage,
                "capabilities": {
                    "word_timestamps_returned": False,
                    "speaker_labels_returned": role_aware,
                    "overlap_labels_returned": role_aware,
                    "role_timestamps_synthetic": role_aware,
                },
                "summary": {
                    "model": model,
                    "status": "completed",
                    "elapsed_sec": round(elapsed, 3),
                    "real_time_factor": round(
                        elapsed / max(profile.duration_sec, 1e-9), 4
                    ),
                    "word_count": len(normalized_words(text)),
                    "character_count": len(text),
                    "cost": usage.get("cost"),
                    "role_aware": role_aware,
                    "domain_context_terms": terms,
                },
            }
            destination.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            rows.append(result["summary"])
            print(
                f"[{index}/{len(models)}] {model}: completed "
                f"words={result['summary']['word_count']} "
                f"rtf={result['summary']['real_time_factor']}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "model": model,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            destination.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "benchmark_type": "openrouter_audio_chat_text_only",
                        "source_id": source_id,
                        "provider": "openrouter",
                        "model": model,
                        "summary": failure,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            rows.append(failure)
            print(
                f"[{index}/{len(models)}] {model}: failed ({type(error).__name__})",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "provider": "openrouter_audio_chat",
        "source_id": source_id,
        "audio_duration_sec": profile.duration_sec,
        "domain_context_terms": terms,
        "requested_models": len(models),
        "completed_models": sum(row["status"] == "completed" for row in rows),
        "failed_models": sum(row["status"] == "failed" for row in rows),
        "total_reported_cost": round(
            sum(float(row.get("cost") or 0.0) for row in rows), 8
        ),
        "models": rows,
        "accuracy_status": "awaiting_human_reference",
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
