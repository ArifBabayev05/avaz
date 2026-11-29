"""Create the private Kaggle research notebook with nbformat, asset hashes and a CPU dry-run mode."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import tarfile
import textwrap

import nbformat as nbf

from question_lab import HERE, ROOT, balanced, digest, read_jsonl, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--control-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kernel-id", default="arifbabayev0520025/avaz-question-pilot-20261019-v1")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    refs = ROOT/"work/tts-data/chatterbox-v1/refs"
    for source, name in ((refs/"arif.wav", "product_ref_original.wav"),
                         (refs/"arif-clean.wav", "product_ref_clean.wav")):
        shutil.copyfile(source, a.dataset_dir/name)
    reference_hashes = {name: digest(a.dataset_dir/name) for name in ("product_ref_original.wav", "product_ref_clean.wav")}
    write_json(a.dataset_dir/"reference_audit.json", reference_hashes)
    snapshot = a.dataset_dir/"serving_snapshot.tar"
    paths = [ROOT/"tools/tts-server/server.py", HERE/"checkpoint_question_probe.py", HERE/"question_lab.py",
             HERE/"question_prosody.py", HERE/"prosody_stats.py"]
    with tarfile.open(snapshot, "w") as tar:
        for path in paths:
            tar.add(path, arcname=str(path.relative_to(ROOT)))
        for path in (a.dataset_dir/"bundle/code").iterdir():
            tar.add(path, arcname="training/tts/chatterbox/"+path.name)
    package_hash = digest(a.dataset_dir/"pilot_bundle.tar")
    package_audit = json.loads((a.dataset_dir/"bundle/pilot_audit.json").read_text())
    dataset_id = json.loads((a.dataset_dir/"dataset-metadata.json").read_text())["id"]
    question_source = package_audit.get("question_source", "question-weak-v1")
    control = json.loads((a.control_run/"run.json").read_text())["identity"]
    model_hash = next(v for k, v in control["assets_sha256"].items() if k.endswith("t3_mtl23ls_v2.safetensors"))
    dev = control["items"]
    all_rows = read_jsonl(HERE/"benchmarks/question_eval_v1.jsonl")
    confirmation = [r["id"] for r in balanced([r for r in all_rows if r["id"] not in dev], 48)]
    constants = {"package_sha256": package_hash, "snapshot_sha256": digest(snapshot), "reference_sha256": reference_hashes,
                 "init_t3_sha256": model_hash, "development_ids": dev, "confirmation_ids": confirmation,
                 "lr": 2e-6, "max_steps": 100, "eval_steps": 25, "warmup_steps": 20,
                 "question_repeat": 4, "owner_repeat": 3, "question_source": question_source,
                 "prefer_separate_prompts": True,
                 "human_approved_question_clips": package_audit["human_approved_question_clips"],
                 "automatic_production_promotion": False}
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):
        text = textwrap.dedent(text).strip()
        ast.parse(text)
        cells.append(nbf.v4.new_code_cell(text))
    md("""# Avaz v1: question-balanced research SFT pilot
    ## Goal
    Test a small adaptation of the frozen product checkpoint, not a new public release.
    Question supervision and reviewed clip counts are pinned in PARAMETERS and pilot_audit.
    The small sample size cannot establish general improvement in question intonation.
    Normal speech and consenting-owner replay protect against narrow overfitting.
    No checkpoint is automatically promoted. Human naturalness review remains required.
    """)
    md("""## Setup
    Private inputs: the pinned question pilot dataset and the existing `azcall-secrets`.
    The controller API token is never included. The existing Drive credential stays outside outputs.
    `AVAZ_QPILOT_DRY_RUN=1` validates package hashes, source splits and commands on CPU;
    it does not claim to validate GPU feature extraction, training or synthesis.
    """)
    code(textwrap.dedent("""
    import os, sys, json, hashlib, pathlib, tarfile, shutil, subprocess, time, tempfile
    from collections import Counter
    DRY_RUN = os.environ.get("AVAZ_QPILOT_DRY_RUN") == "1"
    W = pathlib.Path(os.environ.get("AVAZ_QPILOT_OUTPUT", "/kaggle/working"))
    W.mkdir(parents=True, exist_ok=True)
    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""): h.update(block)
        return h.hexdigest()
    def dump(path, data):
        pathlib.Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\\n")
    def stage(name, **extra):
        dump(W/"stage.json", {"stage": name, "dry_run": DRY_RUN, **extra})
        print("STAGE", name, extra, flush=True)
    PACKAGE = pathlib.Path(os.environ["AVAZ_QPILOT_PACKAGE"]) if os.environ.get("AVAZ_QPILOT_PACKAGE") else next(pathlib.Path("/kaggle/input").rglob("pilot_bundle.tar"))
    INPUT = PACKAGE.parent
    """)+"\nPARAMETERS = "+repr(constants))
    md("""## Checks
    Verify every packaged code and waveform hash, unique clip IDs/text, exact benchmark
    exclusion, and disjoint source/dialogue groups before allocating a GPU model.
    These checks establish packaging/split integrity, not perceptual speech quality.
    """)
    code("""
    assert sha(PACKAGE) == PARAMETERS["package_sha256"]
    assert sha(INPUT/"serving_snapshot.tar") == PARAMETERS["snapshot_sha256"]
    for name, expected in PARAMETERS["reference_sha256"].items(): assert sha(INPUT/name) == expected
    with tarfile.open(PACKAGE) as tar:
        audit = json.load(tar.extractfile("pilot/pilot_audit.json"))
        raw_manifest = tar.extractfile("pilot/data/manifest.jsonl").read()
        assert hashlib.sha256(raw_manifest).hexdigest() == audit["manifest_sha256"]
        rows = [json.loads(s) for s in raw_manifest.decode().splitlines()]
        for name, expected in audit["code_sha256"].items():
            assert hashlib.sha256(tar.extractfile("pilot/code/"+name).read()).hexdigest() == expected
        for row in rows:
            assert hashlib.sha256(tar.extractfile("pilot/data/"+row["audio"]).read()).hexdigest() == row["source_audio_sha256"]
        benchmark = [json.loads(s) for s in tar.extractfile("pilot/question_eval_v1.jsonl").read().decode().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    groups = {s: {r["split_group"] for r in rows if r["split"] == s} for s in ("train", "val")}
    assert not groups["train"] & groups["val"]
    canon = lambda text: " ".join(__import__("re").findall(r"\\w+", text.replace("İ", "i").replace("I", "ı").lower()))
    assert not {canon(r["text"]) for r in rows} & {canon(r["text"]) for r in benchmark}
    assert not (set(PARAMETERS["development_ids"]) & set(PARAMETERS["confirmation_ids"]))
    weighted_train = sum((PARAMETERS["question_repeat"] if r["source"] == PARAMETERS["question_source"] else 1)*(PARAMETERS["owner_repeat"] if r["speaker"] == "arif" else 1) for r in rows if r["split"] == "train")
    assert sum(r["human_question_approved"] for r in rows) == PARAMETERS["human_approved_question_clips"]
    dump(W/"preflight.json", {"counts": audit["counts"], "weighted_train_examples": weighted_train,
                              "manifest_sha256": audit["manifest_sha256"], "research_only": True})
    print(audit["counts"], "weighted training examples", weighted_train)
    stage("package_validated")
    """)
    md("""## Steps
    ### 1. Prepare the isolated runtime
    Use the existing Chatterbox 0.1.7 family and explicit compatible dependency versions.
    Keep the tokenizer and first-letter behaviour matched to the frozen checkpoint.
    """)
    code("""
    if not DRY_RUN:
        T = pathlib.Path("/kaggle/temp/avaz-question-pilot-v1"); T.mkdir(parents=True, exist_ok=True)
        def safe_extract(archive, destination):
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    path = pathlib.PurePosixPath(member.name)
                    assert not path.is_absolute() and ".." not in path.parts and (member.isfile() or member.isdir())
                tar.extractall(destination, filter="data")
        safe_extract(PACKAGE, T)
        safe_extract(INPUT/"serving_snapshot.tar", T/"serving")
        CODE, DATA = T/"pilot/code", T/"pilot/data"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "chatterbox-tts==0.1.7"], check=True)
        deps = ["s3tokenizer==0.3.0", "conformer==0.3.2", "transformers==5.19.0", "diffusers==0.41.0", "accelerate==1.15.0",
                "pykakasi==2.3.0", "resemble-perth", "pyloudnorm", "omegaconf", "einops", "onnx", "soundfile", "librosa",
                "num2words", "fastapi", "uvicorn", "websockets", "safetensors", "tensorboard"]
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *deps], check=True)
        import importlib.metadata as metadata
        dump(W/"dependency_versions.json", {name: metadata.version(name) for name in
            ["torch", "chatterbox-tts", "transformers", "diffusers", "accelerate", "s3tokenizer", "numpy", "librosa", "soundfile"]})
        os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", AZCALL_CB_FIX_DOTLESS_I="0")
    stage("runtime_prepared")
    """)
    md("""### 2. Fetch the frozen initialization and base acoustic model
    Read the already configured private Drive backup. Verify the initialization hash.
    Do not upload, overwrite or publish any existing checkpoint or credential.
    """)
    code("""
    if not DRY_RUN:
        import urllib.request, zipfile
        version = "v1.75.2"; filename = f"rclone-{version}-linux-amd64.zip"
        url = f"https://downloads.rclone.org/{version}/"
        archive = T/filename; urllib.request.urlretrieve(url+filename, archive)
        sums = urllib.request.urlopen(url+"SHA256SUMS").read().decode()
        expected = next(line.split()[0] for line in sums.splitlines() if line.split()[-1].lstrip("*") == filename)
        assert sha(archive) == expected
        with zipfile.ZipFile(archive) as z:
            executable = next(name for name in z.namelist() if name.endswith("/rclone"))
            (T/"rclone").write_bytes(z.read(executable))
        (T/"rclone").chmod(0o755)
        conf = next(pathlib.Path("/kaggle/input").rglob("rclone.conf"))
        conf_dest = pathlib.Path.home()/".config/rclone/rclone.conf"
        conf_dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(conf, conf_dest); conf_dest.chmod(0o600)
        def rc(*args): subprocess.run([str(T/"rclone"), *map(str,args), "--stats", "0", "--retries", "3"], check=True)
        BASE, INIT = T/"base-model", T/"init"
        BASE.mkdir(exist_ok=True); INIT.mkdir(exist_ok=True)
        for name in ["ve.pt", "s3gen.pt", "t3_mtl23ls_v2.safetensors", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]:
            rc("copyto", "gdrive:AzCall-backup/tts/base-model/"+name, BASE/name)
        for name in ["t3_mtl23ls_v2.safetensors", "grapheme_mtl_merged_expanded_v1.json", "export.json"]:
            rc("copyto", "gdrive:AzCall-backup/tts/runs/az-t3-v5s/s1250/"+name, INIT/name)
        assert sha(INIT/"t3_mtl23ls_v2.safetensors") == PARAMETERS["init_t3_sha256"]
        # The exact trained tokenizer is used for BOTH extraction and adaptation.
        shutil.copyfile(INIT/"grapheme_mtl_merged_expanded_v1.json", BASE/"grapheme_mtl_merged_expanded_v1.json")
        dump(W/"model_assets.json", {str(p.relative_to(T)): sha(p) for folder in (BASE, INIT) for p in folder.iterdir() if p.is_file()})
    stage("initialization_verified")
    """)
    md("""### 3. Extract features and run a 100-step low-LR pilot
    Only train-source examples are oversampled. Validation prompts are deterministic.
    This is not DPO, not a WER-only reward, and not a production deployment.
    """)
    code("""
    if not DRY_RUN:
        def logged(command, name, cwd=CODE):
            with (W/name).open("w") as log:
                process = subprocess.Popen(list(map(str, command)), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    log.write(line); log.flush(); print(line.rstrip(), flush=True)
                assert process.wait() == 0, f"{name} failed; see retained log"
        stage("extracting_features")
        logged([sys.executable, CODE/"precompute_tokens.py", "--data", DATA, "--model-dir", BASE,
                "--language-token", "az", "--device", "cuda", "--batch", "16"], "features.log")
        assert len(list((DATA/"preprocess").glob("*.pt"))) == len(rows)
        TRAIN = W/"run"
        command = [sys.executable, CODE/"train_t3.py", "--data", DATA, "--out", TRAIN, "--model-dir", BASE,
                   "--init-t3", INIT, "--language-token", "az", "--lr", str(PARAMETERS["lr"]),
                   "--max-steps", "100", "--eval-steps", "25", "--warmup-steps", "20",
                   "--batch-size", "8", "--grad-accum", "2", "--precision", "fp16", "--workers", "2",
                   "--prefer-separate-prompts",
                   "--oversample", "arif=3", "--oversample-source", PARAMETERS["question_source"]+"=4", "--save-total-limit", "2", "--no-resume"]
        dump(W/"training_command.json", list(map(str, command)))
        stage("training")
        logged(command, "train.log")
        assert (TRAIN/"best/t3_mtl23ls_v2.safetensors").is_file() and (TRAIN/"final/t3_mtl23ls_v2.safetensors").is_file()
        dump(W/"trained_checkpoints.json", {label: {"sha256": sha(TRAIN/label/"t3_mtl23ls_v2.safetensors"),
             "export": json.loads((TRAIN/label/"export.json").read_text())} for label in ("best", "final")})
    stage("training_complete" if not DRY_RUN else "training_skipped_dry_run")
    """)
    md("""### 4. Matched product-backend synthesis
    Compare initialization with the preselected best-validation checkpoint on the same
    Kaggle hardware and exact hybrid voice. 24 development texts plus 48 separate
    confirmation texts, each with two seeds. Perceptual improvement is still unproven.
    """)
    code("""
    if not DRY_RUN:
        plan = W/"evaluation_plan.json"
        dump(plan, {"items": PARAMETERS["development_ids"]+PARAMETERS["confirmation_ids"],
                    "development_ids": PARAMETERS["development_ids"], "confirmation_ids": PARAMETERS["confirmation_ids"]})
        probe = T/"serving/training/tts/checkpoint_question_probe.py"
        for label, checkpoint in (("initialization", INIT), ("best_validation", TRAIN/"best")):
            stage("synthesizing_"+label)
            logged([sys.executable, probe, "--manifest", T/"pilot/question_eval_v1.jsonl", "--plan", plan,
                    "--ckpt", checkpoint, "--base", BASE, "--ref-original", INPUT/"product_ref_original.wav",
                    "--ref-clean", INPUT/"product_ref_clean.wav", "--name", label,
                    "--out", W/"evaluation"/label], "probe-"+label+".log", cwd=probe.parent)
        stage("pilot_complete_unverified_naturalness")
    else:
        stage("cpu_dry_run_validated")
    """)
    md("""## Next Steps
    Download retained checkpoints, provenance and WAVs. Score word errors, duration,
    pauses, pitch reliability and latency; then perform blind native listening.
    Regressions or uncertain results reject promotion. A lower validation loss or a
    finished notebook is not evidence that Avaz sounds more human.
    """)
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nbf.validate(nb)
    path = a.out/"question_pilot.ipynb"
    nbf.write(nb, path)
    write_json(a.out/"kernel-metadata.json", {"id": a.kernel_id,
        "title": a.kernel_id.split("/")[-1].replace("-", " ").title(), "code_file": path.name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
        "dataset_sources": ["arifbabayev0520025/azcall-secrets", dataset_id],
        "competition_sources": [], "kernel_sources": [], "model_sources": []})
    write_json(a.out/"notebook_audit.json", {"notebook_sha256": digest(path), "parameters": constants,
                                             "validation": "schema_and_code_syntax_only"})
    print(json.dumps({"notebook": str(path), "cells": len(cells), "schema_valid": True, "gpu_executed": False}))


if __name__ == "__main__":
    main()
