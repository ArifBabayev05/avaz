"""Audit a frozen audio judge against human preferences, without fitting to them."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from question_lab import digest, write_json


def strict_question_pass(row, confidence):
    return (confidence >= .8 and row["audible_question"] == "yes"
            and (row["question_intonation"] or 0) >= 4 and row["naturalness"] >= 4
            and not row["pronunciation_errors"] and not row["artifacts"])


def calibrate(votes_path, judge_dir):
    if not (judge_dir/"complete.json").exists():
        raise ValueError("judge run is incomplete")
    human = json.loads(votes_path.read_text())
    config = json.loads((judge_dir/"judge_config.json").read_text())
    if config["votes_sha256"] != digest(votes_path):
        raise ValueError("judge used a different human reference identity")
    rows = []
    for vote in human["votes"]:
        if vote["id"] not in config["ids"]:
            continue
        result = json.loads((judge_dir/(vote["id"]+".json")).read_text())
        if set(result["files_in_judge_order"]) != set(vote["files"]):
            raise ValueError("wrong audio pairing")
        expected = dict(zip(vote["files"], vote["audio_sha256"]))
        if any(expected[f] != h for f, h in zip(result["files_in_judge_order"], result["audio_sha256"])):
            raise ValueError("judge audio hash mismatch")
        j = result["judgement"]
        human_choice = vote["chosen_file"] if vote["choice"] in {"A", "B"} else vote["choice"]
        judge_choice = result["selected_file"] if j["preferred"] in {"A", "B"} else j["preferred"]
        passes = [f for side, f in zip(("A", "B"), result["files_in_judge_order"])
                  if strict_question_pass(j[side], j["confidence"])] if vote["question_type"] != "DECL" else []
        rows.append({"id": vote["id"], "text": vote["text"], "question_type": vote["question_type"],
                     "human_choice": human_choice, "judge_choice": judge_choice,
                     "preference_agreement": human_choice == judge_choice,
                     "human_rejected_both": vote["choice"] == "neither",
                     "strict_proxy_passes": passes,
                     "false_accepted_rejected_audio": passes if vote["choice"] == "neither" else [],
                     "human_note": vote.get("note", "")})
    rejected = [r for r in rows if r["human_rejected_both"]]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    agree = sum(r["preference_agreement"] for r in rows)
    false_accept = sum(len(r["false_accepted_rejected_audio"]) for r in rejected)
    summary = {"pairs": len(rows), "preference_agreement": agree,
               "preference_agreement_fraction": agree/len(rows) if rows else None,
               "human_neither_pairs": len(rejected),
               "human_neither_recognized": sum(r["judge_choice"] == "neither" for r in rejected),
               "strict_false_accepts_on_human_rejected_audio": false_accept,
               "human_rejected_audio_denominator": len(rejected)*2,
               "by_type": {k: {"pairs": len(v), "agreement": sum(r["preference_agreement"] for r in v)}
                           for k, v in sorted(by_type.items())},
               "decision": "reject_as_automatic_naturalness_judge" if false_accept or agree < .7*len(rows)
                           else "triage_only_pending_independent_calibration",
               "automatic_training_approval": False,
               "limitation": "Small single-reviewer development probe; A/B preferences are not absolute approvals."}
    return {"summary": summary, "pairs": rows, "human_votes_sha256": digest(votes_path),
            "judge_config_sha256": digest(judge_dir/"judge_config.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--votes", type=Path, required=True)
    p.add_argument("--judge-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("preserve previous calibration")
    result = calibrate(a.votes, a.judge_dir)
    write_json(a.out, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
