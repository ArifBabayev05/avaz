"""Join the existing consented owner replay with a frozen targeted collection.

Preserve targeted split/eligibility metadata. Never reinterpret diagnostic echo
recordings as train clips. Paths are resolved locally before private packaging.
"""
import argparse
import json
from pathlib import Path

from question_lab import digest, read_jsonl, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path,required=True)
    parser.add_argument("--targeted",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError("preserve earlier merged manifests")
    audit=json.loads((args.targeted/"preparation_audit.json").read_text())
    if audit["manifest_sha256"]!=digest(args.targeted/"manifest.jsonl"):
        raise ValueError("targeted manifest changed")
    rows=read_jsonl(args.replay)
    for row in read_jsonl(args.targeted/"manifest.jsonl"):
        if row.get("consent") is not True:raise ValueError("owner consent missing")
        path=args.targeted/row["audio"]
        if digest(path)!=row["audio_sha256"]:raise ValueError("targeted WAV changed")
        rows.append({**row,"audio":str(path.resolve())})
    with args.out.open("x") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    write_json(args.out.with_suffix(".audit.json"),{"replay_sha256":digest(args.replay),
               "targeted_sha256":digest(args.targeted/"manifest.jsonl"),"merged_sha256":digest(args.out),
               "rows":len(rows),"targeted_diagnostic_clips_remain_excluded":True})
    print(json.dumps({"rows":len(rows),"manifest":str(args.out)}))


if __name__ == "__main__":main()
