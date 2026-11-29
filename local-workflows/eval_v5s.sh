#!/bin/zsh
# Avaz-5 (az-t3-v5s): wait for the Kaggle training kernel, pull best/ + the suite synthesis calls, score on the Mac (CPU),
# publish to the A/B. Log: ~/AzCallLocal/eval_v5s.log
cd /Users/arif/Desktop/Projects/AzCall
source scripts/local/kaggle_env.sh
K=work/venvs/local-ai/bin/kaggle; KID=arifbabayev0520025/azcall-train-v5s2
while true; do
  st=$($K kernels status $KID 2>&1 | tail -1)
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%H:%M) kernel: $st"; break;; esac
  sleep 300
done
R=gdrive:AzCall-backup/tts/runs/az-t3-v5s; name=avaz-5; C=~/AzCallLocal/ckpt-avaz-5
mkdir -p $C; rclone copy $R/best $C --checksum 2>&1 | grep -v NOTICE
[ -f $C/t3_mtl23ls_v2.safetensors ] || { echo "no best/ on Drive"; exit 1; }
for f in ~/AzCallLocal/ckpt-az-t3-v4-dpo-pm-s100/*; do b=$(basename $f); [ -e $C/$b ] || ln -s $f $C/$b; done
REF=work/tts-eval/suite/chatterbox-v4-dpo-i/synth
for call in test dialogue long-p0 long-p1 long-p2 probe-s0 probe-s1; do
  D=work/tts-eval/suite/$name/synth/$call; mkdir -p $D
  rclone copy $R/suite-synth/best/$call $D 2>&1 | grep -v NOTICE
  cp $REF/$call/sentences.txt $D/sentences.txt
  python3 -c "
import json,sys; k=json.load(open('$REF/$call/suite_settings.json')); f=k['flags']; f[f.index('--ckpt')+1]='$C'; json.dump(k,open('$D/suite_settings.json','w'),indent=1)"
  echo "$call rows=$(wc -l < $D/results.jsonl 2>/dev/null) wavs=$(ls $D/arif/*.wav 2>/dev/null | wc -l)"
done
scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed --note "Avaz-5: az-t3-v5s, Söhbətgah 82.7 h + 30 h v4 + owner, Kaggle T4 fp16" > ~/AzCallLocal/eval-$name.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log && { echo "suite wants to re-synthesise -> abort"; kill $P; pkill -f "tts_eval_suite.py --name $name"; break; }
  sleep 5
done
grep -E "^\| ($name|chatterbox-v4-dpo-pm-s100|chatterbox-v4-lex) " work/tts-eval/suite/leaderboard.md | cut -c1-120
echo "$(date +%H:%M) eval done"
