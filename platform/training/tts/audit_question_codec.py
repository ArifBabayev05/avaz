"""Measure the native-to-codec diagnostic without treating proxies as approval."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import importlib.metadata
import json
import os
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

from question_lab import HERE,digest,dependency_versions,read_jsonl,write_json
from question_prosody import analyze_audio
from audit_owner_question_recordings import reference_bounds
from rerank import Scorer,words


def compare_traces(left,right,points=101):
    def samples(trace):
        hz=np.array([np.nan if value is None else value for value in trace["f0_hz"]])
        time=np.array(trace["times_s"])
        valid=np.isfinite(hz)&(hz>0)
        if valid.sum()<12:return np.full(points,np.nan)
        t=time[valid];st=12*np.log2(hz[valid]);st-=np.median(st)
        grid=np.linspace(0,trace["duration_s"],points)
        index=np.clip(np.searchsorted(t,grid),0,len(t)-1)
        previous=np.maximum(index-1,0)
        index=np.where(np.abs(t[previous]-grid)<np.abs(t[index]-grid),previous,index)
        return np.where(np.abs(t[index]-grid)<=.02,st[index],np.nan)
    a,b=samples(left),samples(right)
    shared=np.isfinite(a)&np.isfinite(b)
    count=int(shared.sum())
    if count<20:
        return {"shared_voiced_grid_points":count,"pitch_correlation":None,"median_abs_shape_difference_st":None}
    correlation=float(np.corrcoef(a[shared],b[shared])[0,1]) if min(np.std(a[shared]),np.std(b[shared]))>.1 else None
    return {"shared_voiced_grid_points":count,"pitch_correlation":correlation,
            "median_abs_shape_difference_st":float(np.median(np.abs(a[shared]-b[shared]))),
            "alignment":"duration-normalized nearest cross-checked voiced frame within 20ms; no DTW or silent interpolation"}


def analyze(args,idle_check=lambda:None):
    run=json.loads((args.run/"run.json").read_text())["identity"]
    completed=json.loads((args.run/"complete.json").read_text())
    rows=read_jsonl(args.run/"conversions.jsonl")
    expected={(item,repeat) for item in run["items"] for repeat in range(run["repeats"])}
    if (completed["identity"]!=run or completed["completed"]!=len(expected) or len(rows)!=len(expected)
            or {(r["prompt_id"],r["repeat"]) for r in rows}!=expected):
        raise ValueError("codec conversion incomplete or duplicate")
    if digest(args.native_root/"manifest.jsonl")!=run["manifest_sha256"]:
        raise ValueError("native manifest differs from conversion input")
    natives={r["prompt_id"]:r for r in read_jsonl(args.native_root/"manifest.jsonl")}
    for row in rows:
        source=natives[row["prompt_id"]]
        if (source["audio_sha256"]!=row["source_sha256"] or digest(args.native_root/source["audio"])!=row["source_sha256"]
                or digest(args.run/row["audio"])!=row["audio_sha256"]):
            raise ValueError("source/converted audio changed")
    args.out.mkdir(parents=True,exist_ok=True)
    identity={"run_sha256":digest(args.run/"run.json"),"conversions_sha256":digest(args.run/"conversions.jsonl"),
              "asr_assets_sha256":{p.name:digest(p) for p in sorted(args.stt_model.iterdir()) if p.is_file()},
              "dependencies":dependency_versions(),"code_sha256":{p.name:digest(p) for p in
                (Path(__file__),HERE/"question_prosody.py",HERE/"audit_owner_question_recordings.py",
                 HERE/"chatterbox/rerank.py",HERE/"chatterbox/az_tts_text.py",HERE/"chatterbox/spoken_lexicon.tsv")}}
    identity['dependencies']['jiwer']=importlib.metadata.version('jiwer')
    identity['asr']={'device':'cpu','compute_type':'int8','threads':args.threads,
                     'language':'az','word_timestamps':False}
    identity['code_sha256']['question_lab.py']=digest(HERE/'question_lab.py')
    optional=[HERE/'chatterbox/latin_lexicon_claude.json',HERE.parents[1]/'engine/azcall/az_itn.py']
    identity['normalizer_optional_assets_sha256']={str(p):digest(p) if p.is_file() else None for p in optional}
    identity['normalizer_env']={'AZCALL_TTS_LATIN_LEXICON':os.environ.get('AZCALL_TTS_LATIN_LEXICON','1')}
    config=args.out/"analysis_config.json"
    if config.exists() and json.loads(config.read_text())!=identity:
        raise ValueError("codec audit recipe changed; choose a fresh output")
    write_json(config,identity)
    journal=args.out/"measurements.jsonl"
    previous=read_jsonl(journal) if journal.exists() else []
    done={r["key"]:r for r in previous}
    if len(done)!=len(previous):raise ValueError("duplicate codec measurements")
    idle_check()
    scorer=Scorer(args.stt_model,device="cpu",compute_type="int8",cpu_threads=args.threads,use_prosody=False)
    jobs=[]
    for item in run["items"]:
        row=natives[item]
        jobs.append((item+":native",row,args.native_root/row["audio"],row["audio_sha256"],"native",None))
    for row in rows:
        jobs.append((row["prompt_id"]+":codec:"+str(row["repeat"]),row,args.run/row["audio"],row["audio_sha256"],"codec",row["repeat"]))
    if set(done)-{j[0] for j in jobs}:raise ValueError("unknown previous measurement")
    for key,row,path,sha,kind,repeat in jobs:
        if key in done:
            if done[key]["audio_sha256"]!=sha:raise ValueError("cached measurement source changed")
            continue
        idle_check()
        y,sr=sf.read(path,dtype="float32")
        hypothesis,_=scorer.transcribe(y,sr)
        errors=jiwer.process_words(words(row["text"]),words(hypothesis))
        onset,end,noise=reference_bounds(y,sr)
        contour=analyze_audio(y,sr,text=row["text"],kind=row["question_type"],noise_floor_rms=noise,return_trace=True)
        record={"key":key,"prompt_id":row["prompt_id"],"kind":kind,"repeat":repeat,"text":row["text"],
                "question_type":row["question_type"],"audio_sha256":sha,"duration_s":len(y)/sr,
                "hypothesis":hypothesis,"asr_wer":errors.wer,"word_errors":errors.substitutions+errors.deletions+errors.insertions,
                "reference_words":errors.hits+errors.substitutions+errors.deletions,"contour":contour,
                "eligible_for_training":False}
        with journal.open("a") as f:
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n");f.flush()
            __import__("os").fsync(f.fileno())
        done[key]=record
        print(json.dumps({"key":key,"wer":errors.wer,"reliable_terminal_pitch":contour["reliable"]}),flush=True)
    pairs=[]
    for row in rows:
        source=done[row["prompt_id"]+":native"]
        converted=done[row["prompt_id"]+":codec:"+str(row["repeat"])]
        a,b=source["contour"],converted["contour"]
        reliable=a["reliable"] and b["reliable"]
        pairs.append({"prompt_id":row["prompt_id"],"repeat":row["repeat"],"question_type":row["question_type"],
                      "native_asr_wer":source["asr_wer"],"codec_asr_wer":converted["asr_wer"],
                      "duration_ratio":converted["duration_s"]/source["duration_s"],
                      "terminal_pitch_both_reliable":reliable,
                      "native_terminal_delta_st":a.get("final_delta_st") if reliable else None,
                      "codec_terminal_delta_st":b.get("final_delta_st") if reliable else None,
                      **compare_traces(a["trace"],b["trace"])})
    runtime_caveats=(["Resident VC does not expose CFM/RNG controls and can inherit state from preceding TTS requests."]
                     if run.get("endpoint")=="/vc" else [])
    result={"source_utterances":len(run["items"]),"converted_takes":len(rows),"pairs":pairs,
            "asr_macro_wer":{kind:float(np.mean([r["asr_wer"] for r in done.values() if r["kind"]==kind]))
                             for kind in ("native","codec")},
            "both_terminal_pitch_reliable_pairs":sum(p["terminal_pitch_both_reliable"] for p in pairs),
            "median_duration_ratio":float(np.median([p["duration_ratio"] for p in pairs])),
            "T3_bypassed":run["T3_bypassed"],"target_reference":run["target_reference"],
            "automatic_naturalness_approval":False,"automatic_production_promotion":False,
            "assessment":"Descriptive acoustic diagnostic only; native listening still required.",
            "caveats":run["limitations"]+runtime_caveats+["ASR is imperfect even on native speech.",
                       "S3 tokenizer, decoder and target reference are jointly tested; this does not localize a failure to one of them.",
                       "Two repeats per text are repeated measures, not independent native utterances.",
                       "Pitch correlation is not a naturalness or question-intent score."],
            "measurements_sha256":digest(journal),"config_sha256":digest(config)}
    write_json(args.out/"summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"pairs","caveats"}},ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","native-root","stt-model","out"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--threads",type=int,default=2)
    analyze(parser.parse_args())


if __name__ == "__main__":main()
