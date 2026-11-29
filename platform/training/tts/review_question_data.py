"""Private review of real question audio before question-balanced SFT.

Quality metrics only prioritize clips. The explicit human acceptance confirms
audible question intonation, accurate words, one speaker, correct type and clean
audio. Imports recheck source hashes and exclude benchmark lexical overlaps.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil

from mine_question_data import lexical
from question_lab import digest, read_jsonl, write_json, HERE


def refresh_page(out):
    cases = json.loads((out/"manifest.json").read_text())["cases"]
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    html = (HERE/"question_data_review.html").read_text().replace("__CASES_JSON__", data) \
        .replace("__MANIFEST_SHA__", digest(out/"manifest.json"))
    (out/"review.html").write_text(html)
    return {"review": str(out/"review.html"), "manifest_unchanged": True}


def render(ranked, audio_root, heldout, out, limit):
    if out.exists():
        raise ValueError("preserve existing review/votes; choose a fresh directory")
    buckets = defaultdict(list)
    for r in read_jsonl(ranked):
        if not r["triage_flags"]:
            buckets[r["question_type"]].append(r)
    selected = []
    while any(buckets.values()) and len(selected) < limit:
        for kind in sorted(buckets):
            if buckets[kind] and len(selected) < limit:
                selected.append(buckets[kind].pop(0))
    if not selected:
        raise ValueError("no no-flag question audio available")
    # Validate all sources BEFORE creating output or copying audio.
    for r in selected:
        if not re.fullmatch(r"qm-[a-f0-9]{16}", r["id"]):
            raise ValueError("unsafe question ID")
        if digest(audio_root/r["audio"]) != r["audio_sha256"]:
            raise ValueError("source audio changed")
    out.mkdir(parents=True)
    cases = []
    for r in selected:
        filename = r["id"]+".flac"
        shutil.copyfile(audio_root/r["audio"], out/filename)
        cases.append({**r, "original_audio": r["audio"], "audio": filename,
                      "source_audio_root": str(audio_root), "split": "unassigned",
                      "eligible_for_training": False})
    write_json(out/"manifest.json", {"schema": 1, "ranked_sha256": digest(ranked),
                                     "heldout_sha256": digest(heldout), "cases": cases})
    refresh_page(out)
    return {"cases": len(cases), "review": str(out/"review.html"), "training_ready": 0}


def import_reviews(review_dir, votes_path, heldout, out):
    if out.exists():
        raise ValueError("preserve previous human review import")
    manifest = json.loads((review_dir/"manifest.json").read_text())
    votes = json.loads(votes_path.read_text())
    if votes["manifest_sha256"] != digest(review_dir/"manifest.json") or manifest["heldout_sha256"] != digest(heldout):
        raise ValueError("review/held-out identity changed")
    cases = {r["id"]: r for r in manifest["cases"]}
    blocked = {lexical(r["text"]) for r in read_jsonl(heldout)}
    accepted, rejected, seen = [], [], set()
    for vote in votes["reviews"]:
        item_id = vote["id"]
        if item_id not in cases or item_id in seen:
            raise ValueError("unknown/duplicate question review ID")
        seen.add(item_id)
        row = cases[item_id]
        if vote["audio_sha256"] != row["audio_sha256"] or digest(review_dir/row["audio"]) != row["audio_sha256"]:
            raise ValueError("reviewed audio changed")
        if vote["decision"] not in {"accept", "reject", "uncertain"}:
            raise ValueError("invalid review decision")
        if vote["decision"] != "accept":
            rejected.append({"id": item_id, "decision": vote["decision"], "note": vote.get("note", "")})
            continue
        checks = vote.get("checks", {})
        required = {"transcript_correct", "single_speaker", "question_audible", "question_type_correct", "clean_audio"}
        if set(checks) != required or any(checks[k] is not True for k in required):
            raise ValueError("acceptance requires all five explicit listening checks")
        text = " ".join(str(vote.get("text", row["text"])).split())
        kind = vote.get("question_type", row["question_type"])
        if kind not in {"Q_YN", "Q_WH", "Q_ALT", "Q_TAG"}:
            raise ValueError("invalid human-corrected question type")
        if not text.endswith("?") or len(lexical(text).split()) < 3 or lexical(text) in blocked:
            raise ValueError("accepted transcript invalid or overlaps held-out evaluation")
        note = str(vote.get("note", "")).strip()
        # Notes may qualify acceptance to a subphrase rather than the final
        # question contour. Preserve the human decision, but fail closed until
        # the scope has been explicitly resolved. Never infer scope by sentiment.
        accepted.append({**row, "text": text, "source_question_type": row["question_type"], "question_type": kind,
                         "review_status": "human_accepted", "review_checks": checks,
                         "human_note": note, "eligible_for_training": not bool(note),
                         "supervision_scope": "needs_note_resolution" if note else "whole_utterance",
                         "review_export_sha256": digest(votes_path)})
    write_json(out, {"accepted": accepted, "rejected_or_uncertain": rejected,
                     "review_export_sha256": digest(votes_path), "unreviewed": len(cases)-len(seen),
                     "note": "Separate speaker/source split and replay mixture still required before SFT."})
    return {"accepted": len(accepted), "rejected_or_uncertain": len(rejected), "unreviewed": len(cases)-len(seen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("render")
    r.add_argument("--ranked", type=Path, required=True)
    r.add_argument("--audio-root", type=Path, required=True)
    r.add_argument("--limit", type=int, default=12)
    i = sub.add_parser("import")
    i.add_argument("--review-dir", type=Path, required=True)
    i.add_argument("--votes", type=Path, required=True)
    f = sub.add_parser("refresh")
    f.add_argument("--review-dir", type=Path, required=True)
    for parser in (r, i):
        parser.add_argument("--heldout", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.action == "render":
        result = render(a.ranked, a.audio_root, a.heldout, a.out, a.limit)
    elif a.action == "refresh":
        result = refresh_page(a.review_dir)
    else:
        result = import_reviews(a.review_dir, a.votes, a.heldout, a.out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
