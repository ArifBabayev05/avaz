"""Mine review candidates from existing manifests, excluding held-out benchmark text.

An added question mark is NOT acoustic supervision. Export pending review records,
never silently promote punctuation guesses into a question-SFT training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from question_prosody import az_lower, classify


def lexical(text):
    return " ".join(re.findall(r"\w+", az_lower(text)))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def mine(manifests, heldout, punctuation=None, min_s=3., max_s=15., speaker_cap=60, limit=1200):
    blocked = {lexical(r["text"]) for r in rows(heldout)}
    overlay = {r["audio"]: r["text"] for r in rows(punctuation)} if punctuation else {}
    rejected, selected, seen = Counter(), [], set()
    for manifest in manifests:
        for r in rows(manifest):
            raw = r["text"]
            text = overlay.get(r["audio"], raw)
            if lexical(text) != lexical(raw):
                rejected["overlay_changed_words"] += 1
                text = raw
            normalized = lexical(text)
            if normalized in blocked:
                rejected["heldout_overlap"] += 1
                continue
            if normalized in seen:
                rejected["duplicate_text"] += 1
                continue
            duration = float(r.get("duration", 0))
            if not min_s <= duration <= max_s:
                rejected["duration"] += 1
                continue
            label = classify(text)["kind"]
            if label not in {"Q_YN", "Q_WH", "Q_ALT", "Q_TAG"}:
                rejected["not_unambiguous_question_text"] += 1
                continue
            if not 3 <= len(normalized.split()) <= 40:
                rejected["word_count"] += 1
                continue
            seen.add(normalized)
            text_hash = hashlib.sha256(normalized.encode()).hexdigest()
            selected.append({"id": "qm-"+text_hash[:16], "audio": r["audio"], "text": text,
                             "source_text": raw, "speaker": r.get("speaker", "unknown"), "duration": duration,
                             "source_manifest": str(manifest), "text_sha256": text_hash, "question_type": label,
                             "review_status": "pending", "eligible_for_training": False,
                             "review_checks": {"transcript_correct": None, "single_speaker": None,
                                               "question_audible": None, "question_type_correct": None,
                                               "clean_audio": None}})
    # Stable pseudo-random order, so the first episodes don't dominate the sample.
    selected.sort(key=lambda r: r["text_sha256"])
    counts, result = Counter(), []
    for r in selected:
        if counts[r["speaker"]] >= speaker_cap:
            rejected["speaker_cap"] += 1
            continue
        if len(result) == limit:
            rejected["limit"] += 1
            continue
        result.append(r)
        counts[r["speaker"]] += 1
    return result, dict(rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--punctuation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()
    result, rejected = mine(args.manifest, args.heldout, args.punctuation, limit=args.limit)
    if args.out.exists():
        raise SystemExit("choose a fresh output directory")
    args.out.mkdir(parents=True)
    with (args.out/"review_candidates.jsonl").open("w", encoding="utf-8") as f:
        for r in result:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")
    summary = {"candidates": len(result), "hours": round(sum(r["duration"] for r in result)/3600, 3),
               "speakers": len({r["speaker"] for r in result}),
               "by_type": dict(Counter(r["question_type"] for r in result)), "rejected": rejected,
               "training_ready": 0, "heldout_lexical_sha256": hashlib.sha256(args.heldout.read_bytes()).hexdigest()}
    (args.out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
