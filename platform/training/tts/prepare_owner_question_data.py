"""Derive a small lossless owner dataset from explicit native self-listening.

The speaker, not ASR or an audio judge, approved the words/naturalness. ASR
disagreements remain visible. Only owner-confirmed suffix variants are rewritten.
Original recordings and intended statement/question punctuation are never edited.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audit_owner_question_recordings import scan, RECORDER, inspect_wav
from mine_question_data import lexical
from question_lab import HERE, digest, read_jsonl, write_json


def colloquial_transcript(text, hypothesis, confirmed):
    if not confirmed: return text, []
    tokens=list(re.finditer(r"\w+",text))
    heard=lexical(hypothesis).split()
    if len(tokens)!=len(heard): return text, []
    suffixes={"siniz":"siz","sunuz":"suz","sınız":"sız","sünüz":"süz"}
    edits=[]
    for match, actual in zip(tokens,heard):
        written=lexical(match.group())
        for suffix, spoken in suffixes.items():
            candidate=written[:-len(suffix)]+spoken if written.endswith(suffix) else None
            if candidate and candidate==actual and candidate!=written:
                replacement=candidate.capitalize() if match.group()[0].isupper() else candidate
                edits.append({"start":match.start(),"end":match.end(),"written":match.group(),"spoken":replacement})
                break
    result=text
    for edit in reversed(edits):
        result=result[:edit["start"]]+edit["spoken"]+result[edit["end"]:]
    return result,edits


def training_bounds(y,sr):
    from rerank import frame_rms
    frames=frame_rms(y,sr)
    edge=min(30,max(1,len(frames)//5))
    # A changing room floor must not be estimated from only its quietest edge.
    floor=max(1e-6,float(np.percentile(frames,20)),float(np.median(frames[:edge])),float(np.median(frames[-edge:])))
    if float(np.percentile(frames,90))<5*floor:
        return (0.,len(y)/sr),{"reliable_quiet_edges":False,"noise_floor_rms":floor}
    active=np.flatnonzero(frames>=2.2*floor)
    start=max(0.,float(active[0])*.01-.22)
    end=min(len(y)/sr,float(active[-1])*.01+.02+.22)
    return (start,end),{"reliable_quiet_edges":True,"noise_floor_rms":floor,"pad_seconds":.22}


def prepare(args):
    if args.out.exists(): raise ValueError("preserve derived datasets; choose a fresh output")
    if not args.allow_native_selfcheck_over_asr:
        raise ValueError("explicit native-listening authority is required; ASR does not approve the transcript")
    decision=json.loads(args.transcript_confirmation.read_text())
    if decision.get("colloquial_contractions_confirmed") is not True:
        raise ValueError("the owner has not confirmed colloquial short suffixes")
    rows=scan(args.collection,args.prompts,args.heldout)
    spec=json.loads(args.prompts.read_text())
    latest={r["prompt_id"]:r for r in rows}
    if set(latest)!={p["id"] for p in spec["prompts"]}:
        raise ValueError("targeted recording session is not complete")
    summary=json.loads((args.audit/"summary.json").read_text())
    if summary["analysis_sha256"]!=digest(args.audit/"analysis.jsonl"):
        raise ValueError("QC journal changed")
    audited={r["id"]:r for r in read_jsonl(args.audit/"analysis.jsonl")}
    if set(audited)!={r["id"] for r in rows}:
        raise ValueError("QC has not covered the full immutable recording collection")
    blocked={lexical(r["text"]) for r in read_jsonl(args.heldout)}
    selected=[]
    for prompt in spec["prompts"]:
        row=latest[prompt["id"]]; qc=audited[row["id"]]
        if qc["audio_sha256"]!=row["audio_sha256"] or qc["text"]!=row["text"]:
            raise ValueError("QC differs from selected recording")
        text,edits=colloquial_transcript(row["text"],qc["hypothesis"],True)
        if lexical(text) in blocked: raise ValueError("colloquial transcript overlaps excluded evaluation text")
        y,sr=sf.read(args.collection/row["audio"],dtype="float32")
        bounds,trim=training_bounds(y,sr)
        y=y[round(bounds[0]*sr):round(bounds[1]*sr)]
        if not (.6 if row["planned_split"]=="diagnostic_only" else 1.5)<=len(y)/sr<=20:
            raise ValueError("trimmed clip too short/long; retain original and inspect before training")
        divisor=math.gcd(sr,16000)
        y=resample_poly(y,16000//divisor,sr//divisor).astype(np.float32)
        peak=float(np.max(np.abs(y)))
        gain=.9/peak if peak else 1.
        y*=gain  # matches the existing recipe; no denoising or time stretching
        relative="audio/arif/"+row["id"]+".wav"
        selected.append({**row,"audio":relative,"text":text,"script_text":row["text"],
                         "duration":round(len(y)/16000,4),"sample_rate":16000,
                         "original_audio":str(args.collection/row["audio"]),"original_audio_sha256":row["audio_sha256"],
                         "original_sample_rate":sr,"original_sample_rate_preserved":False,
                         "original_signal":{k:row[k] for k in ("duration","peak","rms","clipped_fraction")},
                         "transcript_edits":edits,"transcript_confirmation_sha256":digest(args.transcript_confirmation),
                         "native_approval_basis":"speaker explicitly listened and confirmed words/naturalness in recorder",
                         "original_asr_hypothesis":qc["hypothesis"],"original_asr_wer":qc["exact_asr_wer"],
                         "asr_disagreements_are_not_automatic_native_errors":True,
                         "crop_seconds":bounds,"trim_diagnostics":trim,"peak_gain":gain,
                         "review_status":"human_accepted_after_signal_qc",
                         "eligible_for_training":row["planned_split"]!="diagnostic_only",
                         "no_denoising":True,"no_time_stretching":True,"_wave":y})
    (args.out/"audio/arif").mkdir(parents=True)
    for row in selected:
        sf.write(args.out/row["audio"],row.pop("_wave"),16000,subtype="PCM_16")
        row["audio_sha256"]=digest(args.out/row["audio"])
        row.update(inspect_wav((args.out/row["audio"]).read_bytes()))
    with (args.out/"manifest.jsonl").open("w") as f:
        for row in selected: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    result={"original_takes":len(rows),"selected_latest_prompts":len(selected),
            "planned_split_counts":dict(Counter(r["planned_split"] for r in selected)),
            "eligible_training_or_validation":sum(r["eligible_for_training"] for r in selected),
            "confirmed_suffix_edits":sum(len(r["transcript_edits"]) for r in selected),
            "manifest_sha256":digest(args.out/"manifest.jsonl"),"audit_sha256":digest(args.audit/"analysis.jsonl"),
            "prompts_sha256":digest(args.prompts),"native_confirmation_sha256":digest(args.transcript_confirmation),
            "implementation_sha256":digest(Path(__file__)),"production_checkpoint_changed":False,
            "naturalness_improvement_proven":False,
            "approval_scope":"Native reference supervision, not evidence that the synthetic model improved."}
    write_json(args.out/"preparation_audit.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("collection","audit","transcript-confirmation","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--prompts",type=Path,default=RECORDER/"question_prompts_v1.json")
    parser.add_argument("--heldout",type=Path,default=HERE/"benchmarks/question_eval_v1.jsonl")
    parser.add_argument("--allow-native-selfcheck-over-asr",action="store_true")
    print(json.dumps(prepare(parser.parse_args()),ensure_ascii=False,indent=2))


if __name__ == "__main__":main()
