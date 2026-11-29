"""Join existing corpus quality evidence to mined questions, never auto-accept audio.

ASR agreement and DNSMOS are triage signals, not proof that a question is audible,
the transcript is correct or the clip contains exactly one speaker.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from question_lab import digest, read_jsonl, write_json


def rank(candidates, metrics, root):
    index = {}
    for row in metrics:
        key = row["audio"]
        if key in index and row != index[key]:
            raise ValueError(f"conflicting quality records for {key}")
        index[key] = row
    result = []
    for candidate in candidates:
        row = dict(candidate)
        evidence = index.get(row["audio"])
        reasons = []
        if evidence is None:
            reasons.append("missing_quality_evidence")
        else:
            for key, limit, minimum in (("agreement", .9, True), ("snr_db", 20., True),
                                        ("ovrl_mos", 3., True), ("clip_ratio", .001, False)):
                value = evidence.get(key)
                if value is None or (value < limit if minimum else value > limit):
                    reasons.append("review_"+key)
        path = root/row["audio"]
        if not path.is_file():
            reasons.append("missing_audio")
        row.update(quality_evidence=evidence, triage_flags=reasons,
                   audio_sha256=digest(path) if path.is_file() else None,
                   eligible_for_training=False, review_status="pending")
        result.append(row)
    # Within each type, prefer clean/accurate and shorter examples for human triage.
    result.sort(key=lambda r: (len(r["triage_flags"]),
                               -(r["quality_evidence"] or {}).get("ovrl_mos", 0), r["duration"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--metrics", type=Path, nargs="+", required=True)
    p.add_argument("--audio-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit("choose a fresh audit directory")
    result = rank(read_jsonl(args.candidates), [r for f in args.metrics for r in read_jsonl(f)], args.audio_root)
    args.out.mkdir(parents=True)
    with (args.out/"ranked_candidates.jsonl").open("w") as f:
        for row in result:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    summary = {"candidates": len(result), "training_ready": 0,
               "without_triage_flags": sum(not r["triage_flags"] for r in result),
               "flags": dict(Counter(flag for r in result for flag in r["triage_flags"])),
               "by_type": dict(Counter(r["question_type"] for r in result)),
               "source_sha256": {str(f): digest(f) for f in [args.candidates, *args.metrics]},
               "requires": ["correct transcript", "one speaker", "audible question", "correct type", "clean audio"],
               "note": "No-flag is a review priority, not automatic approval."}
    write_json(args.out/"summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
