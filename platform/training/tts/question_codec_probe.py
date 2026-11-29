"""Native audio -> resident S3 tokenizer/decoder, bypassing T3 text generation.

This is an acoustic bottleneck diagnostic, not a new model or training data.
Uses the existing /vc endpoint only when Studio is idle. Its default original
reference is NOT the hybrid TTS reference; no unsupported causal claim is made.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import time
import urllib.request
import wave

from question_lab import ROOT, digest, get_json, read_jsonl, wait_idle, write_json


def wav_info(data):
    with wave.open(io.BytesIO(data)) as wav:
        rate,channels,width,frames=wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getnframes()
        if channels!=1 or width!=2 or len(wav.readframes(frames))!=frames*2:
            raise ValueError("expected a complete mono PCM16 WAV")
    return rate,frames/rate


def run(args):
    rows=read_jsonl(args.manifest)
    wanted=set(args.items)
    rows=[r for r in rows if r["prompt_id"] in wanted]
    if len(rows)!=len(wanted) or {r["prompt_id"] for r in rows}!=wanted:
        raise ValueError("codec probe requires exactly one frozen native take per prompt")
    if args.repeats<1 or args.idle_grace<0:raise ValueError("invalid probe repetition/idle settings")
    for row in rows:
        source=args.audio_root/row["audio"]
        if digest(source)!=row["audio_sha256"]:raise ValueError("native reference changed")
        rate,_=wav_info(source.read_bytes())
        if rate!=16000:raise ValueError("prepare antialiased 16k input; do not use endpoint linear resampling")
    health=get_json(args.server+"/health")
    if health["status"]!="ready":raise ValueError("resident service not ready")
    assets=[Path(health["base"])/"s3gen.pt",Path(health["ref"])]
    if any(not p.is_file() for p in assets):raise ValueError("run on serving PC to pin actual acoustic assets")
    identity={"schema":"native_codec_probe_v1","manifest_sha256":digest(args.manifest),
              "items":[r["prompt_id"] for r in rows],"repeats":args.repeats,"resident_model":health["model"],
              "assets_sha256":{str(p):digest(p) for p in assets},
              "server_code_sha256":digest(ROOT/"tools/tts-server/server.py"),
              "probe_code_sha256":digest(Path(__file__)),"endpoint":"/vc","T3_bypassed":True,
              "target_reference":"server_default_original_not_hybrid","source_rate":16000,"output_rate":24000,
              "seed_control":"not_exposed_by_resident_vc_endpoint","eligible_for_training":False,
              "evaluation_role":"codec_bottleneck_diagnostic",
              "limitations":["Not a full acoustic ceiling: reference differs from hybrid TTS and RNG is not controlled.",
                             "Use repeated conversion and native listening; no automatic intonation approval."]}
    args.out.mkdir(parents=True,exist_ok=True)
    config=args.out/"run.json"
    if config.exists() and json.loads(config.read_text())["identity"]!=identity:
        raise ValueError("codec probe identity changed; preserve it and choose a fresh directory")
    write_json(config,{"identity":identity})
    journal=args.out/"conversions.jsonl"
    previous=read_jsonl(journal) if journal.exists() else []
    done={(r["prompt_id"],r["repeat"]):r for r in previous}
    if len(done)!=len(previous):raise ValueError("duplicate prior conversion")
    for key,row in done.items():
        if digest(args.out/row["audio"])!=row["audio_sha256"]:raise ValueError("previous conversion WAV changed")
    for row in rows:
        for repeat in range(args.repeats):
            if (row["prompt_id"],repeat) in done:continue
            current=wait_idle(args.server,args.studio,args.idle_grace)
            if current["model"]!=health["model"]:raise ValueError("resident model changed during codec probe")
            started=time.monotonic()
            request=urllib.request.Request(args.server+"/vc",data=(args.audio_root/row["audio"]).read_bytes(),
                                          headers={"Content-Type":"audio/wav"},method="POST")
            with urllib.request.urlopen(request,timeout=180) as response:
                data=response.read()
                metadata={k:response.headers.get(k) for k in ("X-VC-Source-S","X-VC-Audio-S","X-VC-Wall-S")}
            rate,seconds=wav_info(data)
            if rate!=24000:raise ValueError("resident VC changed its output contract")
            filename=f"{row['prompt_id']}-codec-r{repeat}.wav"
            target=args.out/filename
            temporary=target.with_suffix(".wav.tmp");temporary.write_bytes(data);temporary.replace(target)
            result={"id":row["prompt_id"],"prompt_id":row["prompt_id"],"repeat":repeat,"text":row["text"],
                    "question_type":row["question_type"],"audio":filename,"audio_sha256":digest(target),
                    "source_audio":str(args.audio_root/row["audio"]),"source_sha256":row["audio_sha256"],
                    "audio_s":seconds,"wall_s":round(time.monotonic()-started,4),"metadata":metadata,
                    "evaluation_role":"codec_bottleneck_diagnostic","eligible_for_training":False}
            with journal.open("a") as f:
                f.write(json.dumps(result,ensure_ascii=False)+"\n");f.flush()
                __import__("os").fsync(f.fileno())
            done[row["prompt_id"],repeat]=result
            print(json.dumps({"prompt":row["prompt_id"],"repeat":repeat,"completed":len(done),
                              "total":len(rows)*args.repeats,"audio_s":seconds}),flush=True)
    write_json(args.out/"complete.json",{"identity":identity,"completed":len(done)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","audio-root","out"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--items",nargs="+",default=[f"oq-{i:02d}" for i in range(1,9)])
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--idle-grace",type=float,default=5)
    parser.add_argument("--server",default="http://127.0.0.1:8000")
    parser.add_argument("--studio",default="http://127.0.0.1:8900")
    run(parser.parse_args())


if __name__ == "__main__":main()
