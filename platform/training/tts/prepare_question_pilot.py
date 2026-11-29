"""Package a small, explicitly weak-supervised research SFT with normal/owner replay.

This is NOT the human-approved question dataset. It tests whether reweighting
existing real question candidates helps a frozen checkpoint. Nothing here allows
automatic production promotion. Evaluation texts are excluded before packaging.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

import soundfile as sf

from mine_question_data import lexical
from question_lab import digest, read_jsonl, write_json, HERE

sys.path.insert(0, str(HERE/"chatterbox"))
from az_tts_text import normalize


def group_split(group):
    return "val" if hashlib.sha256(group.encode()).digest()[0] % 5 == 0 else "train"


def select(questions, replay, evidence, owner, heldout, replay_seconds, *, human_only=False):
    blocked = {lexical(normalize(r["text"])) for r in heldout}
    selected, seen, lexical_splits = [], set(), {}
    source_audio = {r.get("original_audio", r["audio"]) for r, _ in questions}
    if human_only:
        questions = [(r, root) for r, root in questions
                     if r.get("review_status") == "human_accepted"
                     and r.get("eligible_for_training") is True
                     and r.get("supervision_scope") == "whole_utterance"
                     and not r.get("human_note")]
        qgroups = sorted({"media:"+r["quality_evidence"]["media"] for r, _ in questions},
                         key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        if len(qgroups) < 2:
            raise ValueError("human pilot requires at least two independent source groups")
        # Allocate question source groups explicitly so a tiny gold set cannot
        # accidentally have zero validation groups. Apply the same map to replay.
        nval = max(1, len(qgroups)//5)
        question_splits = {g: "val" if i < nval else "train" for i, g in enumerate(qgroups)}
    else:
        question_splits = {}
    split_for = lambda group: question_splits.get(group, group_split(group))
    def add(row, source, group, root):
        text = normalize(row["text"])
        canon = lexical(text)
        # Punctuation is actual T3 supervision: never discard a question because
        # a statement with the same words has already been selected. Keep both
        # in the SAME partition, while exact duplicate inputs remain deduplicated.
        seen_key = text
        split = split_for(group)
        if (canon in blocked or seen_key in seen or len(canon.split()) < 3
                or canon in lexical_splits and lexical_splits[canon] != split):
            return False
        seen.add(seen_key)
        lexical_splits[canon] = split
        clip_id = "qp-"+hashlib.sha256((source+row["audio"]+text).encode()).hexdigest()[:20]
        selected.append({"id": clip_id, "src": str(root/row["audio"]), "text": text,
                         "text_raw": row["text"], "speaker": row["speaker"], "duration": row["duration"],
                         "split": split, "split_group": group, "source": source,
                         "review_status": ("human_accepted" if source == "question-human-v2" else
                                           "weak_research_only" if source == "question-weak-v1" else "existing_replay"),
                         "human_prosody_approved": source == "question-human-v2",
                         "human_question_approved": source == "question-human-v2" and row.get("question_type", "").startswith("Q_"),
                         "human_question_type": row.get("question_type") if source == "question-human-v2" else None,
                         "review_export_sha256": row.get("review_export_sha256") if source == "question-human-v2" else None,
                         "eligible_for_research_training": True, "production_quality_approved": False})
        return True
    for r, root in questions:
        if r["triage_flags"]:
            continue
        source_audio.add(r["audio"])
        group = "media:"+r["quality_evidence"]["media"]
        add(r, "question-human-v2" if human_only else "question-weak-v1", group, root)
    qcounts = Counter(r["split"] for r in selected)
    if qcounts["train"] < (2 if human_only else 15) or qcounts["val"] < (1 if human_only else 3):
        raise ValueError("not enough source-disjoint question candidates for a meaningful pilot")
    replay = sorted(replay, key=lambda r: hashlib.sha256(r[0]["audio"].encode()).hexdigest())
    seconds, speaker_seconds = Counter(), Counter()
    for r, root in replay:
        m = evidence.get(r["audio"], {})
        if (r["audio"] in source_audio or "?" in r["text"] or not 3 <= r["duration"] <= 15
            or len(r["text"])/r["duration"] > 17 or m.get("agreement", 0) < .9
            or m.get("ovrl_mos", 0) < 3 or m.get("snr_db", 0) < 20 or m.get("clip_ratio", 1) > .001):
            continue
        group = "media:"+m["media"]
        split = split_for(group)
        target = replay_seconds if split == "train" else replay_seconds*.15
        if seconds[split] >= target or speaker_seconds[(split, r["speaker"])] >= target*.2:
            continue
        if add(r, "normal-replay-v1", group, root):
            seconds[split] += r["duration"]
            speaker_seconds[(split, r["speaker"])] += r["duration"]
    for r, root in owner:
        if r.get("consent") is not True or not 1.5 <= r["duration"] <= 20:
            continue
        if "planned_split" in r:
            # New targeted recordings are not legacy replay. Honor their frozen
            # pair/context split and require a real QC approval before ingestion.
            planned = r["planned_split"]
            if planned not in {"train", "validation", "diagnostic_only"}:
                raise ValueError("unknown targeted-owner partition")
            if (planned == "diagnostic_only" or r.get("eligible_for_training") is not True
                    or r.get("review_status") not in {"human_accepted", "human_accepted_after_signal_qc"}):
                continue
            group = "owner-question:"+r["split_group"]
            target_split = "val" if planned == "validation" else "train"
            if group in question_splits and question_splits[group] != target_split:
                raise ValueError("targeted-owner minimal pair split changed")
            question_splits[group] = target_split
            add(r, "question-human-v2", group, root)
            continue
        # Keep dialogue turns together, not randomly split adjacent turns.
        prompt = r.get("prompt_id", Path(r["audio"]).stem).rsplit("-t", 1)[0]
        add(r, "owner-replay-v1", "owner-dialogue:"+prompt, root)
    groups = {split: {r["split_group"] for r in selected if r["split"] == split} for split in ("train", "val")}
    if groups["train"] & groups["val"] or seconds["train"] < replay_seconds*.9:
        raise ValueError("group split leaked or insufficient normal replay")
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ranked", type=Path)
    inputs.add_argument("--reviewed", type=Path)
    p.add_argument("--review-audio-root", type=Path)
    p.add_argument("--dataset-id", default="arifbabayev0520025/avaz-question-pilot-20261019-weak-v1")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--replay-root", type=Path, required=True)
    p.add_argument("--owner-manifest", type=Path, required=True)
    p.add_argument("--owner-root", type=Path, required=True)
    p.add_argument("--metrics", type=Path, nargs="+", required=True)
    p.add_argument("--heldout", type=Path, required=True)
    p.add_argument("--replay-hours", type=float, default=2)
    p.add_argument("--allow-weak-research-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not a.reviewed and not a.allow_weak_research_only:
        raise ValueError("explicit --allow-weak-research-only is required; this is not approved question gold")
    if a.out.exists():
        raise ValueError("choose a fresh pilot directory")
    if a.reviewed:
        if not a.review_audio_root:
            raise ValueError("--review-audio-root is required with --reviewed")
        review = json.loads(a.reviewed.read_text())
        q = [(r, a.review_audio_root) for r in review["accepted"]]
        for row, root in q:
            if digest(root/row["audio"]) != row["audio_sha256"]:
                raise ValueError("reviewed waveform changed")
    else:
        q = [(r, a.replay_root) for r in read_jsonl(a.ranked)]
    r = [(r, a.replay_root) for r in read_jsonl(a.replay_manifest)]
    o = [(r, a.owner_root) for r in read_jsonl(a.owner_manifest)]
    evidence = {r["audio"]: r for path in a.metrics for r in read_jsonl(path)}
    rows = select(q, r, evidence, o, read_jsonl(a.heldout), a.replay_hours*3600, human_only=bool(a.reviewed))
    # Inspect all input audio before writing a package. Never silently discard missing replay.
    for row in rows:
        info = sf.info(row["src"])
        if info.channels != 1 or info.samplerate != 16000:
            raise ValueError(f"precomputed T3 recipe needs mono 16 kHz: {row['src']}")
    bundle = a.out/"bundle"
    (bundle/"data/wavs").mkdir(parents=True)
    (bundle/"code").mkdir()
    for row in rows:
        source = Path(row.pop("src"))
        name = row["id"]+source.suffix
        shutil.copyfile(source, bundle/"data/wavs"/name)
        row.update(audio="wavs/"+name, source_audio=str(source), source_audio_sha256=digest(source))
    with (bundle/"data/manifest.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    # An exact allowlist prevents credentials, private shell config or unrelated project files entering the dataset.
    files = ["precompute_tokens.py", "train_t3.py", "feature_contract.py", "cb_models.py", "az_tts_text.py",
             "spoken_lexicon.tsv", "synth_local.py", "rerank.py"]
    for filename in files:
        shutil.copyfile(HERE/"chatterbox"/filename, bundle/"code"/filename)
    shutil.copyfile(HERE/"prosody_stats.py", bundle/"code/prosody_stats.py")
    shutil.copyfile(a.heldout, bundle/"question_eval_v1.jsonl")
    counts = Counter((row["source"], row["split"]) for row in rows)
    summary = {"schema": 1, "research_only": True, "automatic_production_promotion": False,
               "human_approved_question_clips": sum(r["human_question_approved"] for r in rows),
               "human_approved_prosody_clips": sum(r["human_prosody_approved"] for r in rows),
               "question_source": "question-human-v2" if a.reviewed else "question-weak-v1",
               "limitations": ["Small diagnostic pilot, not evidence of improved naturalness.",
                               "Question type labels are human metadata, not model control tokens."],
               "counts": {f"{s}/{split}": n for (s, split), n in sorted(counts.items())},
               "hours": round(sum(r["duration"] for r in rows)/3600, 4),
               "unique_split_groups": {split: len({r["split_group"] for r in rows if r["split"] == split})
                                       for split in ("train", "val")},
               "manifest_sha256": digest(bundle/"data/manifest.jsonl"), "heldout_sha256": digest(a.heldout),
               "code_sha256": {p.name: digest(p) for p in (bundle/"code").iterdir()},
               "source_sha256": {str(p): digest(p) for p in (a.reviewed or a.ranked, a.replay_manifest, a.owner_manifest, *a.metrics)}}
    write_json(bundle/"pilot_audit.json", summary)
    package = a.out/"pilot_bundle.tar"
    with tarfile.open(package, "w") as tar:
        tar.add(bundle, arcname="pilot")
    write_json(a.out/"dataset-metadata.json", {
        "id": a.dataset_id,
        "title": "Avaz Question Pilot 20261019 " + ("Reviewed V2" if a.reviewed else "Weak V1"), "licenses": [{"name": "other"}],
        "description": "Private research-only adaptation bundle. Human-reviewed questions and replay." if a.reviewed else
                       "Private research-only weak question experiment. No production approval; rights remain with source owners."})
    write_json(a.out/"package_audit.json", {"tar_sha256": digest(package), "bytes": package.stat().st_size,
                                           "training_manifest_sha256": summary["manifest_sha256"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
