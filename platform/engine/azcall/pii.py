from __future__ import annotations

import copy
import re
from dataclasses import dataclass


@dataclass(slots=True)
class Redaction:
    text: str
    entity_counts: dict[str, int]


PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "iban",
        re.compile(r"\bAZ\s*\d{2}(?:[\s-]*[A-Z0-9]){24}\b", re.IGNORECASE),
    ),
    (
        "email",
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:\+?\s*994[\s().-]*)?0?[\s().-]*(?:10|50|51|55|60|70|77|99)(?:[\s().-]*\d){7}(?!\d)"
        ),
    ),
    (
        "payment_card",
        re.compile(r"(?<!\d)(?:\d[\s-]*){15}\d(?!\d)"),
    ),
)


def redact_text(text: str) -> Redaction:
    spans: list[tuple[int, int, str]] = []
    for entity_type, pattern in PATTERNS:
        for match in pattern.finditer(text):
            if any(match.start() < end and match.end() > start for start, end, _ in spans):
                continue
            spans.append((match.start(), match.end(), entity_type))
    counts: dict[str, int] = {}
    redacted = text
    for start, end, entity_type in sorted(spans, reverse=True):
        counts[entity_type] = counts.get(entity_type, 0) + 1
        redacted = f"{redacted[:start]}[{entity_type.upper()}]{redacted[end:]}"
    return Redaction(redacted, counts)


def _public_role(role: object, operator_name: str) -> str:
    normalized = str(role or "").strip().lower()
    if operator_name and normalized == operator_name.strip().lower():
        return "operator"
    if normalized in {"operator", "customer", "system"}:
        return normalized
    return "unknown"


def _dialogue_turns(result: dict, operator_name: str) -> list[dict]:
    words = [
        word
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if str(word.get("text", "")).strip()
    ]
    words.sort(key=lambda word: (float(word.get("start", 0.0)), float(word.get("end", 0.0))))
    turns: list[dict] = []
    for word in words:
        start = float(word.get("start", 0.0))
        end = float(word.get("end", start))
        role = _public_role(word.get("role"), operator_name)
        if (
            not turns
            or turns[-1]["role"] != role
            or start - float(turns[-1]["end"]) > 1.2
        ):
            turns.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "role": role,
                    "overlap": bool(word.get("overlap", False)),
                    "_parts": [str(word.get("text", ""))],
                }
            )
            continue
        turns[-1]["end"] = round(max(float(turns[-1]["end"]), end), 3)
        turns[-1]["overlap"] = turns[-1]["overlap"] or bool(
            word.get("overlap", False)
        )
        turns[-1]["_parts"].append(str(word.get("text", "")))

    for turn in turns:
        turn["text"] = redact_text(
            " ".join(part.strip() for part in turn.pop("_parts") if part.strip())
        ).text
    return turns


def public_redacted_result(result: dict) -> dict:
    """Return a transcript view safe for ordinary tenant users and analytics."""
    public = copy.deepcopy(result)
    operator_name = str(public.get("operator_name") or "")
    dialogue_turns = _dialogue_turns(public, operator_name)
    public["operator_name"] = None
    aggregate_counts: dict[str, int] = {}
    for segment in public.get("transcript", {}).get("segments", []):
        redaction = redact_text(str(segment.get("text", "")))
        segment["text"] = redaction.text
        # Word sequences can reconstruct a value that spans several tokens.
        segment.pop("words", None)
        for entity_type, count in redaction.entity_counts.items():
            aggregate_counts[entity_type] = aggregate_counts.get(entity_type, 0) + count
    public["pii_redaction"] = {
        "applied": True,
        "entity_counts": aggregate_counts,
        "word_level_timestamps_removed": True,
    }
    public.setdefault("transcript", {})["dialogue_turns"] = dialogue_turns
    for attempt in public.get("attempts", []):
        repetition = attempt.get("metrics", {}).get("repetition")
        if repetition is not None:
            repetition["top"] = [
                {"count": item.get("count", 0)} for item in repetition.get("top", [])
            ]
    for finding in public.get("quality", {}).get("findings", []):
        evidence = finding.get("evidence", {})
        if "matches" in evidence:
            evidence["matches"] = ["[REDACTED_GUIDANCE_MATCH]"] * len(
                evidence["matches"]
            )
        if "top" in evidence:
            evidence["top"] = [
                {"count": item.get("count", 0)} for item in evidence.get("top", [])
            ]
    return public
