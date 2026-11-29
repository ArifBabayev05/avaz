from __future__ import annotations

import base64
import copy
import hashlib
import json
import string
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from .evaluation import evaluation_words, prediction_tokens
from .gemini_transcribe import content_id
from .rover import RoverToken, _align_to_anchor
from .validated_candidate_selector import _apply_lexical_edits


PROMPT_VERSION = "bounded-timed-token-choice-v1"
DEFAULT_MODEL = "gemini-3.5-flash"
CONFIDENCE_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class TokenChoice:
    label: str
    text: str
    support: int
    current: bool = False


@dataclass(frozen=True, slots=True)
class TimedDisagreement:
    disagreement_id: str
    anchor_position: int
    start_sec: float
    end_sec: float
    context: str
    choices: tuple[TokenChoice, ...]


def _tokens(result: dict) -> list[RoverToken]:
    return [RoverToken(word, word) for word in prediction_tokens(result)]


def _timed_tokens(result: dict) -> list[tuple[RoverToken, float, float]]:
    rendered: list[tuple[RoverToken, float, float]] = []
    for segment in result.get("transcript", {}).get("segments", []) or []:
        segment_start = float(segment.get("start", 0.0))
        segment_end = max(segment_start, float(segment.get("end", segment_start)))
        words = list(segment.get("words", []) or [])
        if words:
            for word in words:
                start = float(word.get("start", segment_start))
                end = max(start, float(word.get("end", start)))
                for token in evaluation_words(str(word.get("text", ""))):
                    rendered.append((RoverToken(str(len(rendered)), token), start, end))
            continue
        tokens = evaluation_words(str(segment.get("text", "")))
        duration = max(0.0, segment_end - segment_start)
        for index, token in enumerate(tokens):
            start = segment_start + duration * index / max(1, len(tokens))
            end = segment_start + duration * (index + 1) / max(1, len(tokens))
            rendered.append((RoverToken(str(len(rendered)), token), start, end))
    return rendered


def build_disagreements(
    *,
    anchor_result: dict,
    candidate_results: Iterable[dict],
    timing_result: dict,
    minimum_alternative_support: int = 1,
    maximum_options: int = 4,
    context_words: int = 4,
) -> list[TimedDisagreement]:
    if minimum_alternative_support <= 0:
        raise ValueError("minimum_alternative_support must be positive")
    if maximum_options < 2 or maximum_options > len(string.ascii_uppercase):
        raise ValueError("maximum_options must be between 2 and 26")
    if context_words < 0:
        raise ValueError("context_words cannot be negative")

    anchor = _tokens(anchor_result)
    alignments = []
    for result in candidate_results:
        aligned, _gaps = _align_to_anchor(anchor, _tokens(result))
        alignments.append(aligned)

    timed = _timed_tokens(timing_result)
    timed_rover = [token for token, _start, _end in timed]
    timed_alignment, _timed_gaps = _align_to_anchor(anchor, timed_rover)
    timed_by_index = {
        int(token.text): (start, end) for token, start, end in timed
    }

    disagreements: list[TimedDisagreement] = []
    for position, current in enumerate(anchor):
        if current.normalized.startswith("num:") or position == len(anchor) - 1:
            continue
        alternatives = Counter(
            token.normalized
            for aligned in alignments
            if (token := aligned[position]) is not None
            and token.normalized != current.normalized
            and not token.normalized.startswith("num:")
        )
        alternatives = Counter(
            {
                word: support
                for word, support in alternatives.items()
                if support >= minimum_alternative_support
            }
        )
        if not alternatives:
            continue

        current_support = sum(
            1
            for aligned in alignments
            if aligned[position] is not None
            and aligned[position].normalized == current.normalized
        )
        ordered = sorted(alternatives.items(), key=lambda row: (-row[1], row[0]))[
            : maximum_options - 1
        ]
        choices = [TokenChoice("A", current.text, current_support, True)]
        choices.extend(
            TokenChoice(string.ascii_uppercase[index], word, support)
            for index, (word, support) in enumerate(ordered, start=1)
        )
        timing_token = timed_alignment[position]
        if timing_token is not None and int(timing_token.text) in timed_by_index:
            start, end = timed_by_index[int(timing_token.text)]
        else:
            start = max(0.0, float(position) * 0.2)
            end = start + 0.4
        left = max(0, position - context_words)
        right = min(len(anchor), position + context_words + 1)
        context = " ".join(
            f"[{token.text}]" if index == position else token.text
            for index, token in enumerate(anchor[left:right], start=left)
        )
        disagreements.append(
            TimedDisagreement(
                disagreement_id=f"d{len(disagreements) + 1:03d}",
                anchor_position=position,
                start_sec=round(max(0.0, start - 0.35), 3),
                end_sec=round(max(end + 0.35, start + 0.35), 3),
                context=context,
                choices=tuple(choices),
            )
        )
    return disagreements


def disagreements_digest(disagreements: Iterable[TimedDisagreement]) -> str:
    payload = [asdict(row) for row in disagreements]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_prompt(disagreements: Iterable[TimedDisagreement]) -> str:
    rows = list(disagreements)
    if not rows:
        raise ValueError("At least one disagreement is required")
    rendered = [
        "You are a conservative acoustic judge for an 8 kHz Azerbaijani telephone call.",
        "Listen at each supplied timestamp and choose only the option that is literally audible.",
        "A is the current production word. Keep A whenever the sound is unclear, clipped, overlapped, or none of the alternatives is clearly better.",
        "Do not correct grammar, infer intended meaning, translate, or invent another word.",
        "Return one decision for every id. Confidence is high only when the audio clearly distinguishes the chosen option.",
    ]
    for row in rows:
        options = ", ".join(
            f"{choice.label}={choice.text}" for choice in row.choices
        )
        rendered.append(
            f"{row.disagreement_id} | {row.start_sec:.3f}-{row.end_sec:.3f}s | "
            f"context: {row.context} | options: {options}"
        )
    return "\n".join(rendered)


def response_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "choice": {"type": "string"},
                        "confidence": {
                            "type": "string",
                            "enum": list(CONFIDENCE_LEVELS),
                        },
                    },
                    "required": ["id", "choice", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }


def parse_decisions(raw: str, disagreements: Iterable[TimedDisagreement]) -> list[dict]:
    expected = {row.disagreement_id: row for row in disagreements}
    payload = json.loads(raw)
    raw_rows = payload.get("decisions") if isinstance(payload, dict) else None
    if not isinstance(raw_rows, list):
        raise ValueError("Audio selector response has no decisions")
    received: dict[str, dict] = {}
    for raw_row in raw_rows:
        if not isinstance(raw_row, dict):
            continue
        disagreement_id = str(raw_row.get("id", ""))
        if disagreement_id not in expected or disagreement_id in received:
            continue
        allowed = {choice.label for choice in expected[disagreement_id].choices}
        choice = str(raw_row.get("choice", "")).upper()
        confidence = str(raw_row.get("confidence", "")).lower()
        if choice not in allowed:
            choice = "A"
            confidence = "low"
        if confidence not in CONFIDENCE_LEVELS:
            confidence = "low"
        received[disagreement_id] = {
            "id": disagreement_id,
            "choice": choice,
            "confidence": confidence,
        }
    return [
        received.get(
            disagreement_id,
            {"id": disagreement_id, "choice": "A", "confidence": "low"},
        )
        for disagreement_id in expected
    ]


def select_with_audio(
    *,
    audio_path: str | Path,
    api_key: str,
    disagreements: Iterable[TimedDisagreement],
    model: str = DEFAULT_MODEL,
    timeout_sec: float = 120.0,
    client_factory: Callable | None = None,
) -> dict:
    rows = list(disagreements)
    if not api_key:
        raise ValueError("Gemini API key is required")
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    path = Path(audio_path)
    source_id = content_id(path)
    prompt = build_prompt(rows)
    from google.genai import types

    if client_factory is None:
        from google import genai

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=round(timeout_sec * 1000)),
        )
    else:
        client = client_factory(api_key=api_key)
    started = time.time()
    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=path.read_bytes(), mime_type="audio/wav"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=round(timeout_sec * 1000)),
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=response_schema(),
            ),
        )
        decisions = parse_decisions(str(response.text or ""), rows)
        return {
            "schema_version": 1,
            "source_id": source_id,
            "provider": "google_gemini_api",
            "model": model,
            "strategy": PROMPT_VERSION,
            "disagreements_digest": disagreements_digest(rows),
            "disagreements": [asdict(row) for row in rows],
            "decisions": decisions,
            "elapsed_sec": round(time.time() - started, 3),
        }
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def apply_decisions(
    *,
    anchor_result: dict,
    evidence: dict,
    accepted_confidences: Iterable[str] = ("high",),
) -> dict:
    accepted = {str(value).lower() for value in accepted_confidences}
    rows = {
        str(row["disagreement_id"]): row
        for row in evidence.get("disagreements", [])
    }
    selected = prediction_tokens(anchor_result)
    accepted_count = 0
    for decision in evidence.get("decisions", []):
        if str(decision.get("confidence", "")).lower() not in accepted:
            continue
        row = rows.get(str(decision.get("id", "")))
        if row is None:
            continue
        choices = {str(choice["label"]): choice for choice in row.get("choices", [])}
        choice = choices.get(str(decision.get("choice", "")).upper())
        if choice is None or bool(choice.get("current")):
            continue
        position = int(row["anchor_position"])
        if position < 0 or position >= len(selected) - 1:
            continue
        if selected[position].startswith("num:"):
            continue
        replacement = str(choice.get("text", "")).strip()
        if not replacement or replacement.startswith("num:"):
            continue
        selected[position] = replacement
        accepted_count += 1

    rendered, applied = _apply_lexical_edits(anchor_result, selected)
    if not applied and selected != prediction_tokens(anchor_result):
        rendered = copy.deepcopy(anchor_result)
        accepted_count = 0
    rendered["audio_disagreement_selector"] = {
        "strategy": PROMPT_VERSION,
        "model": evidence.get("model"),
        "disagreements_digest": evidence.get("disagreements_digest"),
        "accepted_confidences": sorted(accepted),
        "accepted_change_count": accepted_count,
        "lexical_edit_applied": accepted_count > 0,
        "gold_used": False,
    }
    return rendered
