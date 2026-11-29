"""Chunk planner copied from tools/tts-server/server.py (prepare.py)."""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 360

@dataclass
class Chunk:
    text: str
    gap_ms: int  # silence appended after this chunk (0 for the last one)
    kind: str = "sentence"  # boundary after the chunk: sentence | clause


def word_count(text: str) -> int:
    return len(text.split())


def has_speech(text: str) -> bool:
    """Something to say: a letter or a digit. "...", "?!" or '""' alone would reach the model as a lone "." (and
    crash chatterbox's alignment analyzer); they are dropped."""
    return any(ch.isalnum() for ch in text)


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CLAUSE_END = re.compile(r"(?<=,)\s+")


@dataclass
class Chunk:
    text: str
    gap_ms: int  # silence appended after this chunk (0 for the last one)
    kind: str = "sentence"  # boundary after the chunk: sentence | clause


def word_count(text: str) -> int:
    return len(text.split())


def has_speech(text: str) -> bool:
    """Something to say: a letter or a digit. "...", "?!" or '""' alone would reach the model as a lone "." (and
    crash chatterbox's alignment analyzer); they are dropped."""
    return any(ch.isalnum() for ch in text)


def cap_chars(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """A piece longer than max_chars characters -> halves at word boundaries until every part fits (or is one word)."""
    words = text.split()
    if len(text) <= max_chars or len(words) < 2:
        return [text]
    half = len(words) // 2
    return cap_chars(" ".join(words[:half]), max_chars) + cap_chars(" ".join(words[half:]), max_chars)


def _balanced(words: list[str], max_words: int) -> list[str]:
    """A comma-less run longer than max_words -> near-equal word groups (12 + 12, not 14 + 10)."""
    n = math.ceil(len(words) / max_words)
    size = math.ceil(len(words) / n)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def split_sentence(sentence: str, max_words: int) -> list[str]:
    """One sentence -> pieces of <= max_words, cut at commas first (as scripts/local/tts_say.sh), words last."""
    if word_count(sentence) <= max_words:
        return [sentence]
    pieces: list[str] = []
    cur: list[str] = []
    for clause in CLAUSE_END.split(sentence):
        cw = clause.split()
        if not cw:
            continue
        if len(cw) > max_words:
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces += _balanced(cw, max_words)
            continue
        if cur and len(cur) + len(cw) > max_words:
            pieces.append(" ".join(cur))
            cur = []
        cur += cw
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def plan_chunks(text: str, max_words: int = 14, short_words: int = 3, pause_sentence_ms: int = 300,
                pause_clause_ms: int = 150, keep_clause_comma: bool = False,
                max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Normalised text -> model-sized chunks, the rules of scripts/local/tts_say.sh: every sentence is its own chunk
    (0.3 s pause after it); a sentence over max_words is cut at commas (0.15 s pause), a comma-less run at word
    boundaries; a piece of <= short_words words ("hə, tapdım.") is spoken together with the next piece when the pair
    still fits (a 1-3 word chunk alone sounds clipped, and every call has a fixed cost). The comma ending a clause
    chunk is dropped like in tts_say.sh (the model then closes the clause as a sentence); keep_clause_comma=True keeps
    it (continuing intonation, not yet A/B-tested). Pieces without a letter or digit ("...", "?") are dropped, and a
    piece over max_chars characters is split at words (see MAX_CHUNK_CHARS)."""
    units: list[list[str]] = []
    for sentence in SENTENCE_END.split(" ".join(text.split())):
        sentence = sentence.strip()
        if not sentence:
            continue
        parts = [q for p in split_sentence(sentence, max_words) for q in cap_chars(p, max_chars)]
        if not keep_clause_comma:
            parts = [p.rstrip(" ,") for p in parts]
        parts = [p for p in parts if has_speech(p)]
        units += [[p, "clause" if j < len(parts) - 1 else "sentence"] for j, p in enumerate(parts)]
    merged: list[list[str]] = []
    carry = None  # a tiny piece waiting to be prepended to the next one ("hə, tapdım." + the sentence after it)
    for unit in units:
        if carry is not None:
            if word_count(carry[0]) + word_count(unit[0]) <= max_words:
                unit = [f"{carry[0]} {unit[0]}", unit[1]]
            else:
                merged.append(carry)
            carry = None
        if word_count(unit[0]) <= short_words:
            carry = unit
            continue
        merged.append(unit)
    if carry is not None:  # a tiny last piece joins the one before it
        if merged and word_count(merged[-1][0]) + word_count(carry[0]) <= max_words:
            merged[-1] = [f"{merged[-1][0]} {carry[0]}", carry[1]]
        else:
            merged.append(carry)
    chunks = [Chunk(t, pause_sentence_ms if kind == "sentence" else pause_clause_ms, kind) for t, kind in merged]
    if chunks:
        chunks[-1].gap_ms = 0
    return chunks


# ------------------------------------------------------------------------------------------------ retry policy
