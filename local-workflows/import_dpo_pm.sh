#!/bin/zsh
# Pull the Kaggle DPO-pm checkpoints + suite synthesis calls, re-key the calls to the local ckpt paths, score with the suite (CPU only).
cd /Users/arif/Desktop/Projects/AzCall
R=gdrive:AzCall-backup/tts/runs/az-t3-v4-dpo-pm
REF_KEYS=work/tts-eval/suite/chatterbox-v4-dpo-i/synth
for ck in best step-100; do
  name=chatterbox-v4-dpo-pm; tag=best; [ $ck = step-100 ] && { name=chatterbox-v4-dpo-pm-s100; tag=s100; }
  C=~/AzCallLocal/ckpt-az-t3-v4-dpo-pm-$tag; mkdir -p $C
  rclone copy $R/$ck $C --checksum 2>&1 | grep -v NOTICE
  [ -f $C/t3_mtl23ls_v2.safetensors ] || { echo "no checkpoint $ck"; exit 1; }
  for call in test dialogue long-p0 long-p1 long-p2 probe-s0 probe-s1; do
    D=work/tts-eval/suite/$name/synth/$call; mkdir -p $D
    rclone copy $R/suite-synth/$ck/$call $D 2>&1 | grep -v NOTICE
    cp $REF_KEYS/$call/sentences.txt $D/sentences.txt
    python3 - "$REF_KEYS/$call/suite_settings.json" "$D/suite_settings.json" "$C" <<'PY'
import json, sys
k = json.load(open(sys.argv[1])); f = k["flags"]; f[f.index("--ckpt") + 1] = sys.argv[3]
json.dump(k, open(sys.argv[2], "w"), indent=1)
PY
    n=$(wc -l < $D/results.jsonl 2>/dev/null); w=$(ls $D/arif/*.wav 2>/dev/null | wc -l); echo "$name $call rows=$n wavs=$w"
  done
  scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed \
    --note "Kaggle T4 fp32 DPO, 85 pace-matched pairs, $ck (synthesis on Kaggle, scored on the Mac)" > ~/AzCallLocal/eval-$name.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    if grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log; then echo "suite wants to re-synthesise -> abort"; kill $P; pkill -f "tts_eval_suite.py --name $name"; break; fi
    sleep 5
  done
  grep -E "reuse|WARN" ~/AzCallLocal/eval-$name.log | head -3; grep -E "^\| $name " work/tts-eval/suite/leaderboard.md | cut -c1-120
done
