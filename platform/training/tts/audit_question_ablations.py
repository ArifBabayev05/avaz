"""Hash-checked, text-clustered diagnostic comparison of sampling ablations.

ASR WER is an intelligibility proxy, never a naturalness or intonation approval.
Two seeds of one text are repeated measures, not two independent sentences.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import jiwer
import numpy as np

from question_lab import digest, read_jsonl, write_json
from rerank import words


def load_run(path):
    run = json.loads((path/"run.json").read_text())
    identity = run["identity"]
    completed = json.loads((path/"synthesis_complete.json").read_text())
    if completed["identity"] != identity:
        raise ValueError("completion identity differs from the run")
    analysis_config = json.loads((path/"analysis_config.json").read_text())
    if json.loads((path/"analysis_complete.json").read_text()) != analysis_config:
        raise ValueError("analysis is not completed with its declared configuration")
    if analysis_config["synthesis_sha256"] != digest(path/"synthesis.jsonl"):
        raise ValueError("synthesis journal changed after analysis")
    expected = {(item, seed) for item in identity["items"] for seed in identity["seeds"]}
    synthesis, analysis = read_jsonl(path/"synthesis.jsonl"), read_jsonl(path/"analysis.jsonl")
    indexes = []
    for rows in (synthesis, analysis):
        index = {(r["id"], r["seed"]): r for r in rows}
        if len(index) != len(rows) or set(index) != expected:
            raise ValueError("missing/duplicate/extra takes")
        indexes.append(index)
    for key, row in indexes[1].items():
        source = indexes[0][key]
        if any(row[k] != source[k] for k in ("text", "question_type", "split", "audio_sha256")):
            raise ValueError("analysis take differs from synthesis")
        if Path(source["audio"]).name != source["audio"] or digest(path/source["audio"]) != source["audio_sha256"]:
            raise ValueError("unsafe/changed waveform")
        reference, hypothesis = words(row["text"]), words(row["hyp"])
        edits = jiwer.process_words(reference, hypothesis)
        exact_wer = edits.wer
        if abs(float(row["wer"])-exact_wer) > .00051:
            raise ValueError("saved WER cannot be independently reproduced")
        row["exact_wer"] = exact_wer
        row["word_errors"] = edits.substitutions + edits.deletions + edits.insertions
        row["reference_words"] = edits.hits + edits.substitutions + edits.deletions
    return {"identity": identity, "analysis": analysis_config, "rows": indexes[1], "path": str(path),
            "run_sha256": digest(path/"run.json"), "analysis_sha256": digest(path/"analysis.jsonl")}


def bootstrap_by_text(differences, *, draws=5000, seed=0):
    if len(differences) < 2:
        return None
    values = np.array(list(differences.values()), dtype=float)
    means = values[np.random.default_rng(seed).integers(0, len(values), size=(draws,len(values)))].mean(axis=1)
    return [round(float(v), 6) for v in np.quantile(means, [.025,.975])]


def compare(control, challenger):
    for key in ("manifest_sha256", "model", "assets_sha256", "duration_retries", "repetition_guard"):
        if control["identity"][key] != challenger["identity"][key]:
            raise ValueError("uncontrolled model/corpus/assets: "+key)
    for key in ("stt_model_sha256", "dependencies"):
        if control["analysis"][key] != challenger["analysis"][key]:
            raise ValueError("unmatched analysis stack: "+key)
    if control["analysis"]["code_sha256"]["rerank.py"] != challenger["analysis"]["code_sha256"]["rerank.py"]:
        raise ValueError("unmatched ASR scorer")
    options = control["identity"]["options"], challenger["identity"]["options"]
    changed = {k: [options[0].get(k), options[1].get(k)] for k in options[0].keys()|options[1].keys()
               if options[0].get(k) != options[1].get(k)}
    if not changed or changed.keys()-{"temperature","cfg_weight","exaggeration","cfm_steps"}:
        raise ValueError("not a controlled sampling ablation")
    pairs, by_text, counts = [], defaultdict(list), Counter()
    for key, candidate in challenger["rows"].items():
        baseline = control["rows"].get(key)
        if baseline is None or any(baseline[k] != candidate[k] for k in ("text","question_type","split")):
            raise ValueError("unmatched text/seed/label")
        if candidate["split"] != "held_out_eval":
            raise ValueError("sampling ablations must use the excluded evaluation corpus")
        delta = candidate["exact_wer"]-baseline["exact_wer"]
        counts["better" if delta < -1e-10 else "worse" if delta > 1e-10 else "equal"] += 1
        by_text[key[0]].append(delta)
        pairs.append({"id":key[0],"seed":key[1],"question_type":candidate["question_type"],
                      "control_wer":baseline["exact_wer"],"challenger_wer":candidate["exact_wer"],"wer_delta":delta})
    def aggregate(rows):
        return {"macro_wer":sum(r["exact_wer"] for r in rows)/len(rows),
                "micro_wer":sum(r["word_errors"] for r in rows)/sum(r["reference_words"] for r in rows),
                "word_errors":sum(r["word_errors"] for r in rows),
                "reference_words":sum(r["reference_words"] for r in rows)}
    keys=list(challenger["rows"])
    baseline=aggregate([control["rows"][k] for k in keys])
    candidate=aggregate([challenger["rows"][k] for k in keys])
    pitch_comparable = control["analysis"]["code_sha256"].get("question_prosody.py") == challenger["analysis"]["code_sha256"].get("question_prosody.py")
    return {"texts":len(by_text),"paired_takes":len(pairs),"changed_options":changed,
            "take_wer_comparison":dict(counts),"control":baseline,"challenger":candidate,
            "macro_wer_delta":candidate["macro_wer"]-baseline["macro_wer"],
            "text_cluster_bootstrap_95_interval":bootstrap_by_text({k:sum(v)/len(v) for k,v in by_text.items()}),
            "bootstrap_seed":0,"bootstrap_draws":5000,"pitch_code_matches":pitch_comparable,
            "independent_asr_recalculation":True,"pairs":pairs,
            "automatic_promotion":False,"intonation_improvement_proven":False,
            "caveats":["Small development probe, not a new independent confirmation set.",
                       "Same seeds across settings need not produce the same sampled token path.",
                       "Bootstrap resamples texts, preserving repeated seeds; not a population guarantee.",
                       "ASR errors do not identify pronunciation errors with certainty.",
                       "Historical analysis did not hash ASR tokenizer configuration; model weights/scorer hashes are checked.",
                       "Naturalness and question intent require native listening; pitch is not used for automatic approval."],
            "source_sha256":{name:{"run":r["run_sha256"],"analysis":r["analysis_sha256"]} for name,r in
                              (("control",control),("challenger",challenger))}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control",type=Path,required=True)
    parser.add_argument("--challenger",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists(): raise ValueError("preserve prior audit output")
    result=compare(load_run(args.control),load_run(args.challenger))
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"pairs","caveats","source_sha256"}},ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
