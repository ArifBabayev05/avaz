"""CPU-only, append-safe audit of the targeted owner's immutable WAV takes.

Keeps consent, original WAVs, source hashes and declared split groups intact.
ASR/pitch diagnostics never automatically approve naturalness or training data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

from question_lab import ROOT, HERE, dependency_versions, digest, read_jsonl, write_json
from mine_question_data import lexical

RECORDER = ROOT/"tools/voice-recorder"
sys.path.insert(0,str(RECORDER))
from question_recorder import inspect_wav


def scan(collection, prompts_path, heldout):
    spec = json.loads(prompts_path.read_text())
    identity = json.loads((collection/"collection.json").read_text())
    if identity != {"version":spec["version"],"prompts_sha256":digest(prompts_path)}:
        raise ValueError("recording prompt identity changed")
    prompts = {p["id"]:p for p in spec["prompts"]}
    blocked = {lexical(r["text"]) for r in read_jsonl(heldout)}
    manifest = collection/"manifest.jsonl"
    if not manifest.exists():
        return []
    snapshot = manifest.read_text()
    if snapshot and not snapshot.endswith("\n"):
        raise ValueError("recording manifest append is in progress; retry the same collection")
    rows = [json.loads(s) for s in snapshot.splitlines() if s]
    ids, split_of_group, split_of_text = set(), {}, {}
    for row in rows:
        if row["id"] in ids or not re.fullmatch(r"oqt-[a-f0-9]{32}",row["id"]):
            raise ValueError("duplicate or invalid immutable take ID")
        ids.add(row["id"])
        prompt=prompts.get(row["prompt_id"])
        if prompt is None or any(row[k]!=prompt[p] for k,p in
                                 (("text","text"),("question_type","type"),("split_group","group"),("planned_split","split"))):
            raise ValueError("recording metadata differs from declared prompt")
        if row["prompts_sha256"]!=identity["prompts_sha256"] or row["source"]!=spec["version"]:
            raise ValueError("recording source identity changed")
        if row.get("consent") is not True or row.get("self_checked") is not True:
            raise ValueError("missing explicit speaker consent or listening confirmation")
        if row["planned_split"] not in {"train","validation","diagnostic_only"}:
            raise ValueError("unknown collection partition")
        if row["question_type"] == "Q_ECHO" and row["planned_split"] != "diagnostic_only":
            raise ValueError("context-dependent echo cannot become unconditioned SFT")
        canon = lexical(row["text"])
        if canon in blocked:
            raise ValueError("recording overlaps frozen evaluation text")
        for key, mapping in ((row["split_group"],split_of_group),(canon,split_of_text)):
            if key in mapping and mapping[key]!=row["planned_split"]:
                raise ValueError("minimal-pair/source partition leakage")
            mapping[key]=row["planned_split"]
        source=collection/row["audio"]
        if not source.resolve().is_relative_to(collection.resolve()) or source.suffix != ".wav":
            raise ValueError("recording path escapes collection")
        if digest(source)!=row["audio_sha256"]:
            raise ValueError("recorded waveform was modified")
        signal=inspect_wav(source.read_bytes())
        if any(signal[k]!=row[k] for k in ("sample_rate","channels","sample_width","duration")):
            raise ValueError("recording waveform/header metadata differs")
    return rows


def analyze(args):
    rows=scan(args.collection,args.prompts,args.heldout)
    args.out.mkdir(parents=True,exist_ok=True)
    snapshot={"collection":str(args.collection),"recordings":len(rows),
              "unique_prompts":len({r["prompt_id"] for r in rows}),
              "by_planned_split":dict(Counter(r["planned_split"] for r in rows)),
              "automatic_training_approval":False}
    write_json(args.out/"latest_snapshot.json",snapshot)
    if not rows:
        print(json.dumps({**snapshot,"status":"waiting_for_actual_owner_recordings","asr_loaded":False}))
        return
    import jiwer
    import soundfile as sf
    from rerank import Scorer, words, frame_rms, speech_bounds
    from question_prosody import analyze_audio

    identity={"schema":1,"prompts_sha256":digest(args.prompts),"heldout_sha256":digest(args.heldout),
              "stt_assets_sha256":{p.name:digest(p) for p in sorted(args.stt_model.iterdir()) if p.is_file()},
              "dependencies":dependency_versions(),
              "code_sha256":{str(p.relative_to(ROOT)):digest(p) for p in
                             (Path(__file__),RECORDER/"question_recorder.py",HERE/"question_prosody.py",
                              HERE/"chatterbox/rerank.py",HERE/"chatterbox/az_tts_text.py",HERE/"chatterbox/spoken_lexicon.tsv")}}
    config=args.out/"audit_config.json"
    if config.exists() and json.loads(config.read_text())!=identity:
        raise ValueError("QC implementation/model changed; preserve old audit and choose a new output")
    write_json(config,identity)
    journal=args.out/"analysis.jsonl"
    previous=read_jsonl(journal) if journal.exists() else []
    done={r["id"]:r for r in previous}
    if len(done)!=len(previous): raise ValueError("duplicate prior audit ID")
    current={r["id"]:r for r in rows}
    if done.keys()-current.keys() or any(done[k]["audio_sha256"]!=current[k]["audio_sha256"] for k in done):
        raise ValueError("recording collection is not append-only")
    pending=[r for r in rows if r["id"] not in done]
    scorer=Scorer(args.stt_model,device="cpu",compute_type="int8",cpu_threads=args.threads,use_prosody=False)
    for row in pending:
        y,sr=sf.read(args.collection/row["audio"],dtype="float32")
        hypothesis,times=scorer.transcribe(y,sr,word_timestamps=True)
        edits=jiwer.process_words(words(row["text"]),words(hypothesis))
        metrics=analyze_audio(y,sr,text=row["text"],kind=row["question_type"],word_times=times)
        onset,offset=speech_bounds(y,sr)
        # Exclude deliberate lead/tail silence when comparing native/model rhythm.
        frames=frame_rms(y,sr)
        begin,end=round(onset/.01),round(offset/.01)
        active_frames=frames[begin:end]
        threshold=np.percentile(frames,90)*.12
        internal_pause=float(np.mean(active_frames<threshold)) if len(active_frames) else None
        flags=[]
        if edits.wer>0: flags.append("asr_word_mismatch_needs_listening_not_automatic_rejection")
        if onset<.12: flags.append("little_leading_room_needs_onset_check")
        if len(y)/sr-offset<.12: flags.append("little_trailing_room_check_last_syllable")
        if row["sample_rate"]<22050: flags.append("low_original_sample_rate")
        result={**row,"hypothesis":hypothesis,"exact_asr_wer":edits.wer,"asr_word_times":times,
                "word_errors":edits.substitutions+edits.deletions+edits.insertions,
                "reference_words":edits.hits+edits.substitutions+edits.deletions,
                "lead_silence_s":round(onset,4),"tail_silence_s":round(len(y)/sr-offset,4),
                "internal_pause_ratio":internal_pause,"contour":metrics,"review_flags":flags,
                "review_status":"pending_native_acoustic_and_transcript_review","eligible_for_training":False,
                "naturalness_approval":"not_inferred_from_asr_or_pitch"}
        with journal.open("a") as f:
            f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n"); f.flush()
            __import__("os").fsync(f.fileno())
        done[row["id"]]=result
        print(json.dumps({"id":row["id"],"prompt":row["prompt_id"],"wer":edits.wer,"flags":flags}),flush=True)
    latest={r["prompt_id"]:r["id"] for r in rows}
    write_json(args.out/"summary.json",{**snapshot,"analyzed":len(done),"latest_takes":latest,
                                       "flag_counts":dict(Counter(f for r in done.values() for f in r["review_flags"])),
                                       "pitch_unreliable":sum(not r["contour"]["reliable"] for r in done.values()),
                                       "analysis_sha256":digest(journal)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection",type=Path,required=True)
    parser.add_argument("--prompts",type=Path,default=RECORDER/"question_prompts_v1.json")
    parser.add_argument("--heldout",type=Path,default=HERE/"benchmarks/question_eval_v1.jsonl")
    parser.add_argument("--stt-model",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    if args.threads<1: raise ValueError("threads must be positive")
    analyze(args)


if __name__ == "__main__": main()
