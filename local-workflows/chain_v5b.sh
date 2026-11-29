#!/bin/zsh
# After Avaz-5 (az-t3-v5s) is scored: run the pace-matched DPO kernel on it, then score its best/ and step-100/ on the Mac.
cd /Users/arif/Desktop/Projects/AzCall
source scripts/local/kaggle_env.sh
K=work/venvs/local-ai/bin/kaggle


sleep 120
while true; do st=$($K kernels status arifbabayev0520025/azcall-dpo-v5b 2>&1 | tail -1); case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%H:%M) dpo kernel: $st"; break;; esac; sleep 300; done
R=gdrive:AzCall-backup/tts/runs/az-t3-v5s1250-dpo; REF=work/tts-eval/suite/chatterbox-v4-dpo-i/synth
for ck in best step-100; do
  name=avaz-5b-dpo; [ $ck = step-100 ] && name=avaz-5b-dpo-s100; C=~/AzCallLocal/ckpt-$name; mkdir -p $C
  rclone copy $R/$ck $C --checksum 2>&1 | grep -v NOTICE
  [ -f $C/t3_mtl23ls_v2.safetensors ] || { echo "no $ck"; continue; }
  for f in ~/AzCallLocal/ckpt-az-t3-v4-dpo-pm-s100/*; do b=$(basename $f); [ -e $C/$b ] || ln -s $f $C/$b; done
  for call in test dialogue long-p0 long-p1 long-p2 probe-s0 probe-s1; do
    D=work/tts-eval/suite/$name/synth/$call; mkdir -p $D
    rclone copy $R/suite-synth/$ck/$call $D 2>&1 | grep -v NOTICE
    cp $REF/$call/sentences.txt $D/sentences.txt
    python3 -c "
import json; k=json.load(open('$REF/$call/suite_settings.json')); f=k['flags']; f[f.index('--ckpt')+1]='$C'; json.dump(k,open('$D/suite_settings.json','w'),indent=1)"
  done
  scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed --note "Avaz-5 step 1250 + pace-matched DPO ($ck), 400 Claude2 sentences, dpace 0.25" > ~/AzCallLocal/eval-$name.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log && { kill $P; pkill -f "tts_eval_suite.py --name $name"; echo "$name wanted resynth - aborted"; break; }; sleep 5; done
done
grep -E "^\| (avaz-5b-dpo|avaz-5b-dpo-s100|avaz-5-s1250|chatterbox-v4-dpo-pm-s100|chatterbox-v4-lex) " work/tts-eval/suite/leaderboard.md | cut -c1-120
echo "$(date +%H:%M) chain done"
work/venvs/local-ai/bin/python scripts/local/judge_suite_claude.py chatterbox-v4-dpo-pm-s100 avaz-5-s1250 avaz-5b-dpo avaz-5b-dpo-s100 2>&1 | tail -6
echo "$(date +%H:%M) v5b judged"
