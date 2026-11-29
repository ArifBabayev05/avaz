"""Quick word-accuracy scorer for a DEV packet (e.g. representative v04, which the official owner-Gold
evaluator refuses because candidates were revealed). Use only for tuning; report on targeted v05.

Both sides: Azerbaijani number words -> digits (az_itn), lowercase, punctuation removed.
Numbers: micro accuracy of the engine's digit-level numeric entities (azcall.evaluation), 1 - edits/entities.
Usage: dev_score.py <packet_dir> <dump.json> [<dump.json> ...]
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.az_itn import normalize as itn  # noqa: E402
from azcall.evaluation import edit_counts, evaluation_words, numeric_entities  # noqa: E402


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", itn(text)).lower().replace("i̇", "i")
    text = re.sub(r"\bnote:.*", " ", text)  # annotator notes are not speech
    text = re.sub(r"(\d)-(\w)", r"\1\2", text)  # "4-də" -> "4də"
    text = re.sub(r"[^\w\s]", " ", text)
    raw = text.split()
    # "bir" inside a spelled code ("V, bir, səkkiz") is the digit 1, not the article.
    raw = ["1" if t == "bir" and any(len(n) == 1 or any(c.isdigit() for c in n)
                                     for n in raw[max(0, i - 1):i] + raw[i + 1:i + 2]) else t
           for i, t in enumerate(raw)]
    text = " ".join(raw)
    # Codes (VIN, plates, contract numbers) are written "V18K..." or spelled "V 1 8 K ...": compare them
    # character by character so formatting does not count as recognition errors.
    tokens = []
    for token in text.split():
        tokens.extend(list(token) if any(ch.isdigit() for ch in token) else [token])
    merged: list[str] = []
    for token in tokens:  # re-join runs of single characters into one code token
        if len(token) == 1 and merged and len(merged[-1]) >= 1 and merged[-1][-1:].isalnum() and (
            merged[-1].isdigit() or len(merged[-1]) == 1 or any(c.isdigit() for c in merged[-1])
        ) and (token.isdigit() or any(c.isdigit() for c in merged[-1])):
            merged[-1] += token
        else:
            merged.append(token)
    return " ".join(merged)


def main() -> None:
    packet = Path(sys.argv[1])
    gold_dir = next((packet / "gold" / "drafts").iterdir())
    refs, raw_refs = {}, {}
    for path in gold_dir.glob("call_*.json"):
        segments = json.loads(path.read_text())["segments"]
        raw_refs[path.stem] = re.sub(r"\bnote:.*", " ", " ".join(s.get("text", "") for s in segments
                                                                if not s.get("unintelligible")))
        refs[path.stem] = norm(raw_refs[path.stem])
    for dump_path in sys.argv[2:]:
        dump = json.loads(Path(dump_path).read_text())
        ids = sorted(k for k in refs if k in dump and refs[k])
        out = jiwer.process_words([refs[k] for k in ids], [norm(dump[k]["text"]) for k in ids])
        errors = out.substitutions + out.deletions + out.insertions
        words = sum(len(refs[k].split()) for k in ids)
        number_edits = [edit_counts(numeric_entities(evaluation_words(raw_refs[k])),
                                    numeric_entities(evaluation_words(dump[k]["text"]))) for k in ids]
        entities = sum(e.reference_length for e in number_edits)
        number_errors = sum(e.substitutions + e.deletions + e.insertions for e in number_edits)
        print(f"{(1 - errors / words) * 100:6.2f}%  ({errors}/{words}, {len(ids)} clips)  "
              f"numbers {(1 - number_errors / entities) * 100:6.2f}% ({number_errors}/{entities})  {Path(dump_path).stem}")


if __name__ == "__main__":
    main()
