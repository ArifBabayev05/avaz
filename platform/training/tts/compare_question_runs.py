"""Build a private, seed-matched control/challenger listening page with provenance.

Never compare unrelated texts or pretend a new synthesis setting is a new model.
The exported evaluation votes cannot become training data through the importer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

from question_lab import digest, read_jsonl, write_json, HERE
from mine_question_data import lexical


def checkpoint_contract(a, b, serving_snapshot, evaluation_plan):
    """Opt-in model comparison. All acoustic/text/runtime inputs remain frozen."""
    if serving_snapshot is None or evaluation_plan is None:
        raise ValueError("checkpoint comparison requires the frozen serving snapshot and evaluation plan")
    for key in ("manifest_sha256", "plan_sha256", "items", "seeds", "options", "duration_retries",
                "repetition_guard", "serving_code_sha256"):
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError("uncontrolled checkpoint comparison: "+key)
    def assets(identity):
        result={Path(path).name:value for path,value in identity["assets_sha256"].items()}
        required={"t3_mtl23ls_v2.safetensors","grapheme_mtl_merged_expanded_v1.json", "s3gen.pt", "ve.pt",
                  "product_ref_original.wav","product_ref_clean.wav"}
        if len(result)!=len(identity["assets_sha256"]) or set(result)!=required:
            raise ValueError("checkpoint assets missing, ambiguous or unexpected")
        if any(not re.fullmatch(r"[a-f0-9]{64}",value) for value in result.values()):
            raise ValueError("invalid checkpoint asset hash")
        if identity["model"].rsplit(":",1)[-1]!=result["t3_mtl23ls_v2.safetensors"]:
            raise ValueError("model identity does not identify its T3 weights")
        return result
    left,right=assets(a),assets(b)
    for name in left.keys()-{"t3_mtl23ls_v2.safetensors"}:
        if left[name]!=right[name]:raise ValueError("checkpoint comparison changed frozen asset: "+name)
    if left["t3_mtl23ls_v2.safetensors"]==right["t3_mtl23ls_v2.safetensors"]:
        raise ValueError("checkpoint weights are identical")
    with tarfile.open(serving_snapshot) as archive:
        server_source=archive.extractfile("tools/tts-server/server.py").read()
    if hashlib.sha256(server_source).hexdigest()!=a["serving_code_sha256"]:
        raise ValueError("serving runtime differs from frozen experiment snapshot")
    if digest(evaluation_plan)!=a["plan_sha256"]:
        raise ValueError("evaluation plan changed after synthesis")
    plan=json.loads(evaluation_plan.read_text())
    dev,confirmation=plan["development_ids"],plan["confirmation_ids"]
    if (len(dev)!=len(set(dev)) or len(confirmation)!=len(set(confirmation)) or set(dev)&set(confirmation)
            or len(plan["items"])!=len(set(plan["items"])) or set(dev+confirmation)!=set(plan["items"])
            or set(plan["items"])!=set(a["items"])):
        raise ValueError("development/confirmation plan overlaps or is incomplete")
    roles={item:"development_diagnostic" for item in dev}
    roles.update({item:"confirmation_held_out" for item in confirmation})
    return roles,{"serving_snapshot_sha256":digest(serving_snapshot),"evaluation_plan_sha256":digest(evaluation_plan),
                  "changed_asset":"t3_mtl23ls_v2.safetensors", "frozen_assets":{k:v for k,v in left.items() if k!="t3_mtl23ls_v2.safetensors"},
                  "limitation":"Schema-1 probes attest server code and frozen snapshot, not every installed runtime dependency."}


def build(control, challenger, out, seed=0, *, checkpoint_comparison=False, serving_snapshot=None,
          evaluation_plan=None, role="all"):
    if out.exists():
        raise ValueError("preserve prior review and votes; choose a fresh output directory")
    for run in (control, challenger):
        if not (run/"synthesis_complete.json").exists():
            raise ValueError("both synthesis runs must be complete")
    sources = {label: {"path": str(run), "run_sha256": digest(run/"run.json"),
                        "identity": json.loads((run/"run.json").read_text())["identity"]}
               for label, run in (("control", control), ("challenger", challenger))}
    roles,contract={},None
    if checkpoint_comparison:
        roles,contract=checkpoint_contract(sources["control"]["identity"],sources["challenger"]["identity"],serving_snapshot,evaluation_plan)
    else:
        if role!="all" or serving_snapshot is not None or evaluation_plan is not None:
            raise ValueError("role and frozen model-proof inputs require explicit checkpoint comparison")
        for key in ("manifest_sha256", "model", "assets_sha256", "duration_retries", "repetition_guard"):
            if sources["control"]["identity"][key] != sources["challenger"]["identity"][key]:
                raise ValueError(f"uncontrolled experiment identity: {key}")
    if role not in {"all","development","confirmation"}:raise ValueError("unknown review role")
    baseline_rows = read_jsonl(control/"synthesis.jsonl")
    challenger_rows = read_jsonl(challenger/"synthesis.jsonl")
    for rows in (baseline_rows, challenger_rows):
        if len({(r["id"], r["seed"]) for r in rows}) != len(rows):
            raise ValueError("duplicate synthesis take")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", r["id"]) or Path(r["audio"]).name != r["audio"] for r in rows):
            raise ValueError("unsafe synthesis filename/ID")
    if checkpoint_comparison:
        for label,run,rows in (("control",control,baseline_rows),("challenger",challenger,challenger_rows)):
            identity=sources[label]["identity"]
            expected={(item,s) for item in identity["items"] for s in identity["seeds"]}
            completed=json.loads((run/"synthesis_complete.json").read_text())
            if ({(r["id"],r["seed"]) for r in rows}!=expected or completed.get("identity")!=identity
                    or completed.get("completed")!=len(expected)):
                raise ValueError("checkpoint synthesis completion is incomplete or inconsistent")
            for row in rows:
                if digest(run/row["audio"])!=row["audio_sha256"]:raise ValueError("checkpoint waveform changed")
        text_by_id={r["id"]:r["text"] for r in baseline_rows}
        dev_words={lexical(text_by_id[k]) for k,v in roles.items() if v=="development_diagnostic"}
        if any(lexical(text_by_id[k]) in dev_words for k,v in roles.items() if v=="confirmation_held_out"):
            raise ValueError("confirmation shares a lexical family with development")
    baseline = {(r["id"], r["seed"]): r for r in baseline_rows}
    pairs = []
    for row in challenger_rows:
        if row["seed"] != seed:
            continue
        expected_role={"development":"development_diagnostic","confirmation":"confirmation_held_out"}.get(role)
        if expected_role and roles[row["id"]]!=expected_role:continue
        a = baseline.get((row["id"], seed))
        if a is None or any(a[k] != row[k] for k in ("text", "question_type", "split")):
            raise ValueError("missing or mismatched control text/seed")
        if a["split"] != "held_out_eval":
            raise ValueError("comparison must stay excluded from training")
        for run, take in ((control, a), (challenger, row)):
            if digest(run/take["audio"]) != take["audio_sha256"]:
                raise ValueError("audio changed since synthesis")
        if a["audio_sha256"] != row["audio_sha256"]:
            pairs.append((a, row))
    if not pairs:
        raise ValueError("no distinct seed-matched pairs")
    out.mkdir(parents=True)
    cases, records = [], []
    for a, b in pairs:
        files = []
        for i, (run, take) in enumerate(((control, a), (challenger, b))):
            filename = f"{take['id']}-s{seed}-take{i}.wav"
            shutil.copyfile(run/take["audio"], out/filename)
            files.append(filename)
            records.append({**take, "audio": filename, "origin_run": str(run), "origin_audio": take["audio"],
                            "evaluation_role":roles.get(take["id"],"development_diagnostic")})
        cases.append({"id": a["id"], "text": a["text"], "question_type": a["question_type"],
                      "context": a.get("context"), "files": files,
                      "audio_sha256": [a["audio_sha256"], b["audio_sha256"]],
                      "split": "held_out_eval", "evaluation_role": roles.get(a["id"],"development_diagnostic"),
                      "eligible_for_training": False})
    write_json(out/"run.json", {"schema": "question_comparison_v1", "sources": sources,
                                "seed": seed, "pairs": len(cases), "automatic_promotion": False,
                                "comparison_mode":"checkpoint" if checkpoint_comparison else "sampling",
                                "role_filter":role,"checkpoint_contract":contract})
    with (out/"comparison.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    run_id = digest(out/"run.json")
    review_id = hashlib.sha256((run_id+data).encode()).hexdigest()
    html = (HERE/"question_review.html").read_text().replace("__CASES_JSON__", data) \
        .replace("__RUN_ID__", run_id).replace("__REVIEW_ID__", review_id)
    (out/"review.html").write_text(html)
    return {"pairs": len(cases), "review": str(out/"review.html"), "public": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--challenger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-comparison", action="store_true")
    p.add_argument("--serving-snapshot", type=Path)
    p.add_argument("--evaluation-plan", type=Path)
    p.add_argument("--role",choices=["all","development","confirmation"],default="all")
    args = p.parse_args()
    print(json.dumps(build(args.control, args.challenger, args.out, args.seed,
                           checkpoint_comparison=args.checkpoint_comparison,serving_snapshot=args.serving_snapshot,
                           evaluation_plan=args.evaluation_plan,role=args.role)))


if __name__ == "__main__":
    main()
