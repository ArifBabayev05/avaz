"""Validate blind listening exports against immutable audio, without making training pairs.

A forced A/B preference is not an absolute quality approval. Notes stay verbatim;
no sentiment heuristic silently relabels them as accepted or rejected training data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from question_lab import digest, read_jsonl, write_json


def verified_review_cases(run,export):
    """Bind modern exports to the exact immutable review, without executing HTML."""
    if 'review_sha256' not in export:return None # Preserve legacy export support.
    html=(run/'review.html').read_text()
    marker='const cases='
    if html.count(marker)!=1:raise ValueError('missing/ambiguous review cases')
    tail=html.split(marker,1)[1]
    cases,end=json.JSONDecoder().raw_decode(tail)
    match=re.match(r",run='([0-9a-f]{64})',review='([0-9a-f]{64})'",tail[end:])
    if match is None:raise ValueError('review identity missing')
    run_id,review_id=match.groups()
    if run_id!=digest(run/'run.json') or hashlib.sha256((run_id+tail[:end]).encode()).hexdigest()!=review_id:
        raise ValueError('review page identity changed')
    if export['review_sha256']!=review_id:raise ValueError('vote export belongs to a different review')
    indexed={c['id']:c for c in cases}
    if len(indexed)!=len(cases):raise ValueError('duplicate review case ID')
    return indexed


def validate(run, export):
    if export.get("run_sha256") != digest(run/"run.json"):
        raise ValueError("vote export belongs to a different run")
    review_cases=verified_review_cases(run,export)
    manifest = "comparison.jsonl" if json.loads((run/"run.json").read_text()).get("schema") == "question_comparison_v1" \
        else "synthesis.jsonl"
    records = read_jsonl(run/manifest)
    takes = {r["audio"]: r for r in records}
    if len(takes) != len(records):
        raise ValueError("duplicate synthesis filenames")
    result, seen = [], set()
    for vote in export["votes"]:
        item_id = vote["id"]
        if item_id in seen:
            raise ValueError("duplicate vote ID")
        seen.add(item_id)
        if review_cases is not None:
            if item_id not in review_cases:raise ValueError('unknown review case')
            case=review_cases[item_id]
            if any(vote.get(k)!=case.get(k) for k in ('id','text','question_type','context','files',
                    'audio_sha256','split','evaluation_role','eligible_for_training')):
                raise ValueError('vote case differs from the immutable review')
        files, order, choice = vote["files"], vote["order"], vote["choice"]
        if len(files) != 2 or len(set(files)) != 2 or sorted(order) != [0, 1]:
            raise ValueError("invalid A/B pairing")
        if choice not in {"A", "B", "tie", "neither"}:
            raise ValueError("invalid vote choice")
        selected = files[order[0 if choice == "A" else 1]] if choice in {"A", "B"} else None
        if vote.get("chosen_file") != selected:
            raise ValueError("chosen_file does not match randomized A/B order")
        hashes = []
        roles = []
        for filename in files:
            if Path(filename).name != filename or filename not in takes:
                raise ValueError("unknown/unsafe audio filename")
            row = takes[filename]
            if any(vote[k] != row[k] for k in ("id", "text", "question_type")):
                raise ValueError("vote text/type/ID does not match synthesis")
            if row.get("split") != "held_out_eval":
                raise ValueError("this importer accepts held-out evaluation only")
            if digest(run/filename) != row["audio_sha256"]:
                raise ValueError("audio content changed since synthesis")
            hashes.append(row["audio_sha256"])
            roles.append(row.get("evaluation_role","development_diagnostic"))
        if len(set(roles))!=1 or roles[0] not in {"development_diagnostic","confirmation_held_out"}:
            raise ValueError("A/B pair has inconsistent or unknown evaluation roles")
        if "audio_sha256" in vote and vote["audio_sha256"] != hashes:
            raise ValueError("exported audio hashes do not match synthesis")
        result.append({**vote, "audio_sha256": hashes,
                       "identical_audio": hashes[0] == hashes[1],
                       "split": "held_out_eval", "eligible_for_training": False,
                       "absolute_quality_approved": None,
                       "evaluation_role": takes[files[0]].get("evaluation_role","development_diagnostic"),
                       "selected_seed": takes[selected]["seed"] if selected else None})
    by_type = defaultdict(list)
    for row in result:
        by_type[row["question_type"]].append(row)
    summary = {"n": len(result), "choices": dict(Counter(r["choice"] for r in result)),
               "notes": sum(bool(r.get("note")) for r in result),
               "identical_audio_pairs": sum(r["identical_audio"] for r in result),
               "by_evaluation_role": {role: {"n":sum(r["evaluation_role"]==role for r in result),
                                              "choices":dict(Counter(r["choice"] for r in result if r["evaluation_role"]==role))}
                                      for role in sorted({r["evaluation_role"] for r in result})},
               "by_type": {kind: {"n": len(items),
                                   "choices": dict(Counter(r["choice"] for r in items))}
                           for kind, items in sorted(by_type.items())},
               "training_pairs_created": 0, "automatic_promotion": False,
               "interpretation": "A/B is relative preference, not absolute approval; one reviewer, selected probe only."}
    if review_cases is not None:
        summary['expected_review_cases']=len(review_cases)
        summary['missing_review_case_ids']=sorted(set(review_cases)-seen)
        summary['review_identity_verified']=True
    return {"source_run_sha256": export["run_sha256"], "votes": result, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("preserve the prior import; choose a fresh output file")
    result = validate(args.run, json.loads(args.votes.read_text()))
    result["source_votes_sha256"] = digest(args.votes)
    write_json(args.out, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
