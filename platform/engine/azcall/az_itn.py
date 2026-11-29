"""Azerbaijani inverse text normalization: spoken number words -> digits.

"qırx beş manat iyirmi beş qəpik" -> "45 manat 25 qəpik"
"sıfır əlli bir" -> "051" (leading zeros are kept, as in phone numbers)
"iyirmi üçü" -> "23ü" (case suffix attached to the last number word is preserved)
"""
from __future__ import annotations

import re

UNITS = {"sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dörd": 4, "beş": 5, "altı": 6,
         "yeddi": 7, "səkkiz": 8, "doqquz": 9}
TENS = {"on": 10, "iyirmi": 20, "otuz": 30, "qırx": 40, "əlli": 50, "altmış": 60,
        "yetmiş": 70, "səksən": 80, "doxsan": 90}
SCALES = {"yüz": 100, "min": 1000, "milyon": 1_000_000, "milyard": 1_000_000_000}
NUMBER_WORDS = {**UNITS, **TENS, **SCALES}
# Words that look like numbers but usually are not ("bir" as an article is handled below).
_TOKEN = re.compile(r"(\w+)|(\W+)", re.UNICODE)


def _split_suffix(word: str) -> tuple[str, str] | None:
    lower = word.lower()
    if lower in NUMBER_WORDS:
        return lower, ""
    # Allow case/ordinal suffixes on the final word: üçü, beşdə, iyirminci, onuncu, ...
    for base in sorted(NUMBER_WORDS, key=len, reverse=True):
        if lower.startswith(base) and len(lower) - len(base) <= 5:
            suffix = word[len(base):]
            if re.fullmatch(r"[a-zəğıöüçş'-]+", suffix.lower()):
                return base, suffix
    return None


def _value(words: list[str]) -> int:
    total, current = 0, 0
    for word in words:
        if word in SCALES:
            scale = SCALES[word]
            if scale == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * scale
                current = 0
        else:
            current += NUMBER_WORDS[word]
    return total + current


def _render(words: list[str]) -> str:
    # A run that starts with "sıfır" is a digit string (phone, card, code): keep each group.
    if words[0] == "sıfır" or (len(words) > 1 and all(w in UNITS for w in words)):
        groups: list[str] = []
        current: list[str] = []
        for word in words:
            if word == "sıfır" and not current:
                groups.append("0")
                continue
            # Two unit words in a row ("bir iki") are separate digits, not one number.
            if current and word in UNITS and current[-1] in UNITS:
                groups.append(str(_value(current)))
                current = [word]
            else:
                current.append(word)
        if current:
            groups.append(str(_value(current)))
        return "".join(groups)
    return str(_value(words))


def normalize(text: str) -> str:
    tokens = [m.group(0) for m in _TOKEN.finditer(text)]
    out: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        parsed = _split_suffix(token) if token.strip() and token[0].isalpha() else None
        if parsed is None:
            out.append(token)
            index += 1
            continue
        run: list[str] = []
        suffix = ""
        cursor = index
        while cursor < len(tokens):
            piece = tokens[cursor]
            parsed = _split_suffix(piece) if piece.strip() and piece[0].isalpha() else None
            if parsed is None:
                break
            base, suffix_here = parsed
            run.append(base)
            cursor += 1
            suffix = suffix_here
            if suffix_here:
                break
            # Only plain whitespace may join number words.
            if cursor < len(tokens) and tokens[cursor].strip() == "" and cursor + 1 < len(tokens):
                nxt = _split_suffix(tokens[cursor + 1]) if tokens[cursor + 1][:1].isalpha() else None
                if nxt is not None:
                    cursor += 1
                    continue
            break
        # "bir" alone is usually the article "a/one" in speech: keep it as a word.
        if run == ["bir"] and not suffix:
            out.append(token)
            index += 1
            continue
        out.append(_render(run) + suffix)
        index = cursor
    return "".join(out)
