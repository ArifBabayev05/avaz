"""Run small isolated parameter ablations before resuming the long control.

Uses only the resident service. The 12 ablation texts are part of the already
human-reviewed development probe, not a new independent test set.
"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    lock = (args.quality_root/"question-followups.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("a follow-up worker is already active; do not duplicate it")
    here = Path(__file__).resolve().parent
    base = [sys.executable, str(here/"question_lab.py"), "synth",
            "--manifest", str(here/"benchmarks/question_eval_v1.jsonl"),
            "--voice", "arif-hybrid", "--reference-file", str(args.reference)]
    jobs = [
        ("question-ex070-cfg035-20261019", ["--limit", "12", "--seeds", "0", "1",
                                          "--exaggeration", ".7", "--cfg-weight", ".35"]),
        ("question-ex085-cfg035-20261019", ["--limit", "12", "--seeds", "0", "1",
                                          "--exaggeration", ".85", "--cfg-weight", ".35"]),
        ("question-cfm5-20261019", ["--limit", "12", "--seeds", "0", "1", "--cfm-steps", "5"]),
        ("question-temp065-20261019", ["--limit", "12", "--seeds", "0", "1", "--temperature", ".65"]),
        ("question-full-control-20261019", ["--seeds", "0", "1", "2"]),
    ]
    for name, options in jobs:
        print(json.dumps({"starting": name}), flush=True)
        with (args.quality_root/(name+".log")).open("a") as log:
            subprocess.run(base+options+["--out", str(args.quality_root/name)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(json.dumps({"completed": name}), flush=True)


if __name__ == "__main__":
    main()
