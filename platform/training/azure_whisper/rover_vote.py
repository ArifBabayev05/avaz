"""Word-level majority vote (ROVER-style) across several transcripts of the same clips.

Each transcript is aligned to a pivot (the first dump) with difflib; for every pivot slot the votes are
the aligned words (or an empty vote for a deletion), and insertions are kept when most transcripts
contain them. Used to combine several LLM-fused outputs (self-consistency).
Usage: rover_vote.py out.json pivot.json other1.json other2.json ...
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path


def key(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def vote(texts: list[str]) -> str:
    pivot = texts[0].split()
    slots = [Counter({w: 1}) for w in pivot]
    inserts: list[Counter] = [Counter() for _ in range(len(pivot) + 1)]
    for other in texts[1:]:
        words = other.split()
        matched = [False] * len(pivot)
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, [key(w) for w in pivot], [key(w) for w in words],
                                                   autojunk=False).get_opcodes():
            if tag in ("equal", "replace"):
                for k, i in enumerate(range(i1, i2)):
                    if j1 + k < j2:
                        slots[i][words[j1 + k]] += 1
                        matched[i] = True
                if tag == "replace" and (j2 - j1) > (i2 - i1):
                    inserts[i2][" ".join(words[j1 + (i2 - i1):j2])] += 1
            elif tag == "insert":
                inserts[i1][" ".join(words[j1:j2])] += 1
        for i, ok in enumerate(matched):
            if not ok:
                slots[i][""] += 1
    need = len(texts) / 2
    out: list[str] = []
    for i in range(len(pivot) + 1):
        if inserts[i]:
            phrase, count = inserts[i].most_common(1)[0]
            if count > need:
                out.append(phrase)
        if i < len(pivot):
            word, _ = slots[i].most_common(1)[0]
            if word:
                out.append(word)
    return " ".join(out)


def main() -> None:
    out, *paths = sys.argv[1:]
    dumps = [json.loads(Path(p).read_text()) for p in paths]
    clips = sorted(set.intersection(*(set(d) for d in dumps)))
    Path(out).write_text(json.dumps({c: {"text": vote([d[c]["text"] for d in dumps])} for c in clips},
                                    ensure_ascii=False, indent=1))
    print(len(clips), "clips voted from", len(paths), "transcripts")


if __name__ == "__main__":
    main()
