from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from .audio import AudioInspector
from .gemini_transcribe import content_id


DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_PROMPT_VERSION = "conservative-verbatim-v1"
DEFAULT_AUDIO_TRANSPORT = "files"
INLINE_AUDIO_LIMIT_BYTES = 20 * 1024 * 1024


PROMPTS = {
    "conservative-verbatim-v1": """You are an acoustic adjudicator for a real Azerbaijani call-centre recording.
Listen to the entire audio carefully. The two transcripts below are imperfect
candidates for the same audio. Produce only the exact verbatim Azerbaijani speech
that is actually audible. Do not translate, summarize, improve grammar, invent
missing words, or copy a candidate when the audio disagrees. Preserve fillers,
repetitions, names, amounts, dates, times, and numbers. Split a segment only when
the speaking role changes. Use operator, customer, or unknown. Return only the
requested JSON.
""",
    "role-grounded-verbatim-v2": """You are the final acoustic transcriber for a real Azerbaijani call-centre recording.
Listen to the complete audio at least twice in your internal analysis: first for
the exact words and numbers, then for turn order and speaking roles. The two
candidate transcripts are fallible hints, not authority.

Transcribe every intelligible utterance exactly once in chronological order.
Preserve short acknowledgements, fillers, repetitions, colloquial Azerbaijani,
names, product names, amounts, dates, times, phone digits, and grammatical
mistakes. Never translate, summarize, polish, complete, or infer inaudible text.
Do not duplicate one audible phrase across adjacent segments. If simultaneous
speakers say different audible words, keep each utterance once in its own role.

Assign operator to the call-centre agent and customer to the caller using the
whole conversation, voice continuity, greeting, questions, and answers. Do not
swap roles merely because speakers overlap. Use unknown only when the audio and
conversation truly do not establish the role. Split segments only at a real role
change. Before returning, silently verify that all audible numbers and every
short response are present and that the roles do not alternate without an
audible speaker change. Return only the requested JSON.
""",
    "conservative-multi-evidence-v3": """You are an acoustic adjudicator for a real Azerbaijani call-centre recording.
Listen to the complete audio carefully. Several independent systems proposed
imperfect transcripts of the same audio. Their differences may expose words
another system missed, but the audio is the only authority. Agreement is useful
evidence only when it matches the sound.

Produce the exact verbatim Azerbaijani speech that is actually audible. Preserve
short replies, fillers, repetitions, names, product names, amounts, dates,
times, and number sequences. Do not translate, summarize, improve grammar,
combine alternative phrases, or invent missing words. Emit each audible phrase
once. Split a segment only when the speaking role changes, and use operator,
customer, or unknown. Check every candidate disagreement against the audio
before returning only the requested JSON.
""",
    "gold-adapted-multi-evidence-v4": """You are an acoustic adjudicator for a real Azerbaijani call-centre recording.
Listen to the complete target audio carefully. Several independent systems
proposed imperfect transcripts of that target audio. The audio is the only
authority.

The prompt also contains separate, previously verified Azerbaijani telephone
examples. They are not continuations of the target call and none of their words
may be copied unless the same words are genuinely audible in the target. Use
them only to learn recurring recognition confusions, colloquial pronunciation,
and the expected verbatim transcription style.

Produce the exact verbatim Azerbaijani speech actually audible in the target.
Preserve short replies, fillers, repetitions, names, product names, amounts,
dates, times, and number sequences. Do not translate, summarize, improve
grammar, combine alternatives, or invent missing words. Emit each audible
phrase once. Split a segment only when the speaking role changes, and use
operator, customer, or unknown. Return only the requested JSON.
""",
}


def response_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {
                            "type": "string",
                            "enum": ["operator", "customer", "unknown"],
                        },
                        "text": {"type": "string"},
                    },
                    "required": ["role", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["segments"],
        "additionalProperties": False,
    }


def _candidate_text(result: dict) -> str:
    transcript = result.get("transcript")
    if not isinstance(transcript, dict):
        return ""
    rendered: list[str] = []
    for segment in transcript.get("segments", []) or []:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        role = str(segment.get("role", "")).strip().lower()
        if role not in {"operator", "customer", "unknown"}:
            speaker = segment.get("speaker")
            role = f"speaker_{speaker}" if speaker is not None else "unknown"
        rendered.append(f"[{role}] {text}")
    if rendered:
        return "\n".join(rendered)
    return str(transcript.get("text", "")).strip()


def normalize_domain_examples(examples: tuple[dict, ...] | list[dict]) -> tuple[dict, ...]:
    if len(examples) > 32:
        raise ValueError("Gemini adjudicator accepts at most 32 domain examples")
    rendered: list[dict] = []
    total_characters = 0
    for index, raw in enumerate(examples):
        if not isinstance(raw, dict):
            raise ValueError("Gemini adjudicator domain examples must be objects")
        candidate_text = " ".join(str(raw.get("candidate_text", "")).split())
        verified_text = " ".join(str(raw.get("verified_text", "")).split())
        if not candidate_text or not verified_text:
            raise ValueError(
                f"Gemini adjudicator domain example {index + 1} is missing text"
            )
        total_characters += len(candidate_text) + len(verified_text)
        rendered.append(
            {
                "example_id": str(raw.get("example_id") or index + 1),
                "candidate_text": candidate_text,
                "verified_text": verified_text,
            }
        )
    if total_characters > 24_000:
        raise ValueError("Gemini adjudicator domain examples exceed 24000 characters")
    return tuple(rendered)


def domain_examples_digest(examples: tuple[dict, ...] | list[dict]) -> str:
    normalized = normalize_domain_examples(examples)
    encoded = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_prompt(
    first: dict,
    second: dict,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    additional_candidates: tuple[dict, ...] = (),
    domain_examples: tuple[dict, ...] = (),
) -> str:
    try:
        instruction = PROMPTS[prompt_version]
    except KeyError as error:
        raise ValueError(f"Unknown Gemini adjudicator prompt: {prompt_version}") from error
    candidates = (first, second, *additional_candidates)
    candidate_texts = [_candidate_text(candidate) for candidate in candidates]
    if any(not text for text in candidate_texts):
        raise ValueError("All adjudicator candidates must contain transcript text")
    normalized_examples = normalize_domain_examples(domain_examples)
    if normalized_examples and prompt_version != "gold-adapted-multi-evidence-v4":
        raise ValueError("Domain examples require the gold-adapted prompt")
    rendered = [instruction]
    if normalized_examples:
        examples = []
        for index, example in enumerate(normalized_examples, start=1):
            examples.append(
                f"VERIFIED EXAMPLE {index}\n"
                f"Imperfect recognition: {example['candidate_text']}\n"
                f"Verified verbatim audio: {example['verified_text']}"
            )
        rendered.append(
            "SEPARATE VERIFIED TELEPHONE EXAMPLES (not the target call):\n\n"
            + "\n\n".join(examples)
        )
    for index, text in enumerate(candidate_texts):
        label = chr(ord("A") + index)
        kind = (
            "production ensemble"
            if index == 0
            else "dedicated speech model"
            if index == 1
            else "additional independent speech model"
        )
        rendered.append(f"CANDIDATE {label} ({kind}):\n{text}")
    return "\n\n".join(rendered)


def _parse_segments(raw: str) -> list[dict]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini adjudicator returned invalid JSON") from error
    rows = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Gemini adjudicator response has no segments")
    segments: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        role = str(row.get("role", "unknown")).strip().lower()
        if role not in {"operator", "customer", "unknown"}:
            role = "unknown"
        segments.append({"role": role, "text": text})
    if not segments:
        raise ValueError("Gemini adjudicator returned an empty transcript")
    return segments


def _add_proportional_timing(segments: list[dict], duration_sec: float) -> list[dict]:
    weights = [max(1, len(segment["text"].split())) for segment in segments]
    total = sum(weights)
    cursor = 0.0
    rendered: list[dict] = []
    for index, (segment, weight) in enumerate(zip(segments, weights)):
        end = duration_sec if index == len(segments) - 1 else cursor + duration_sec * weight / total
        rendered.append(
            {
                "start": round(cursor, 3),
                "end": round(end, 3),
                "role": segment["role"],
                "speaker": segment["role"],
                "text": segment["text"],
                "words": [],
            }
        )
        cursor = end
    return rendered


def adjudicate(
    *,
    audio_path: str | Path,
    api_key: str,
    first: dict,
    second: dict,
    model: str = DEFAULT_MODEL,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    audio_transport: str = DEFAULT_AUDIO_TRANSPORT,
    timeout_sec: float = 120.0,
    thinking_level: str | None = None,
    additional_candidates: tuple[dict, ...] = (),
    domain_examples: tuple[dict, ...] = (),
    client_factory: Callable | None = None,
) -> dict:
    if not api_key:
        raise ValueError("Gemini API key is required")
    if timeout_sec <= 0:
        raise ValueError("Gemini adjudicator timeout must be positive")
    normalized_thinking = (
        str(thinking_level).strip().upper() if thinking_level is not None else None
    )
    if normalized_thinking not in {None, "MINIMAL", "LOW", "MEDIUM", "HIGH"}:
        raise ValueError("Gemini adjudicator thinking level is invalid")
    if audio_transport not in {"files", "inline"}:
        raise ValueError("Gemini adjudicator audio transport must be files or inline")
    path = Path(audio_path)
    interactions_api = model.startswith("gemini-omni")
    if (audio_transport == "inline" or interactions_api) and path.stat().st_size > INLINE_AUDIO_LIMIT_BYTES:
        raise ValueError("Inline Gemini audio exceeds the 20 MB request limit")
    source_id = content_id(path)
    candidates = (first, second, *additional_candidates)
    candidate_source_ids = {
        str(candidate.get("source_id", "")) for candidate in candidates
    }
    if candidate_source_ids != {source_id}:
        raise ValueError("Adjudicator candidates must match the audio content id")
    prompt = build_prompt(
        first,
        second,
        prompt_version=prompt_version,
        additional_candidates=additional_candidates,
        domain_examples=domain_examples,
    )
    normalized_examples = normalize_domain_examples(domain_examples)
    examples_digest = domain_examples_digest(normalized_examples)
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
        if interactions_api:
            response = client.interactions.create(
                model=model,
                input=[
                    {
                        "type": "audio",
                        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                        "mime_type": "audio/wav",
                    },
                    {"type": "text", "text": prompt},
                ],
                generation_config={
                    "max_output_tokens": 8192,
                    **(
                        {"thinking_level": normalized_thinking}
                        if normalized_thinking is not None
                        else {}
                    ),
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema_": response_schema(),
                },
                timeout=timeout_sec,
            )
            raw_response = str(response.output_text or "")
        elif audio_transport == "inline":
            audio_content = types.Part.from_bytes(
                data=path.read_bytes(), mime_type="audio/wav"
            )
        else:
            uploaded = client.files.upload(file=path)
            audio_content = uploaded
        if not interactions_api:
            response = client.models.generate_content(
                model=model,
                contents=[audio_content, prompt],
                config=types.GenerateContentConfig(
                    http_options=types.HttpOptions(timeout=round(timeout_sec * 1000)),
                    temperature=0,
                    response_mime_type="application/json",
                    response_json_schema=response_schema(),
                    thinking_config=(
                        types.ThinkingConfig(thinking_level=normalized_thinking)
                        if normalized_thinking is not None
                        else None
                    ),
                ),
            )
            raw_response = str(response.text or "")
        segments = _parse_segments(raw_response)
        profile = AudioInspector().inspect(path)
        timed_segments = _add_proportional_timing(segments, profile.duration_sec)
        elapsed = time.time() - started
        text = " ".join(segment["text"] for segment in timed_segments)
        return {
            "schema_version": 1,
            "source_id": source_id,
            "provider": "google_gemini_api",
            "model": model,
            "model_family": "google-gemini-audio-adjudicator",
            "audio": {
                "path": str(path),
                "duration_sec": profile.duration_sec,
                "sample_rate_hz": profile.sample_rate_hz,
                "channels": profile.channels,
            },
            "transcript": {
                "language": "aze",
                "text": text,
                "segments": timed_segments,
            },
            "diarization": {
                "turns": [],
                "overlap_intervals": [],
                "strategy": "not_available_from_audio_adjudicator",
            },
            "role_mapping": {},
            "capabilities": {
                "prompt_version": prompt_version,
                "audio_transport": audio_transport,
                "timeout_sec": timeout_sec,
                "thinking_level": normalized_thinking,
                "candidate_models": [
                    str(candidate.get("model", "unknown"))
                    for candidate in candidates
                ],
                "candidate_count": len(candidates),
                "domain_example_count": len(normalized_examples),
                "domain_examples_digest": examples_digest,
                "acoustic_evidence_used": True,
                "api_surface": (
                    "interactions" if interactions_api else "generate_content"
                ),
                "native_timestamps": False,
                "native_diarization": False,
            },
            "summary": {
                "status": "completed",
                "word_count": len(text.split()),
                "elapsed_sec": round(elapsed, 3),
                "accuracy_status": "awaiting_human_reference",
            },
        }
    finally:
        try:
            if uploaded is not None:
                client.files.delete(name=uploaded.name)
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
