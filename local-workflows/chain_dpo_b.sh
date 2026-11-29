#!/bin/zsh
# DPO round b of Avaz-4.5: wait for the takes (gen_b_mac.sh), Claude slip judge + pace-matched pairs, push the
# Kaggle kernel azcall-dpo-b (retries while Kaggle's GPU session limit is reached), then score best/ and step-100/ here.
cd /Users/arif/Desktop/Projects/AzCall
source scripts/local/kaggle_env.sh
K=work/venvs/local-ai/bin/kaggle
# takes: ~/AzCallLocal/gen_b_mac.sh (Mac MPS; the PC hard-resets under load). Then the Claude slip judge + pairs here.
until grep -q GEN_B_MAC_DONE ~/AzCallLocal/gen_b_mac.log 2>/dev/null; do sleep 120; done
D=$HOME/AzCallLocal/dpo-b-cands; CB=training/tts/chatterbox; PY=work/venvs/local-ai/bin/python
$PY $CB/judge_slips_claude.py --candidates $D/candidates.jsonl --out $D/judged.jsonl --workers 8
$PY $CB/build_pm_pairs.py --candidates $D/candidates.jsonl --out $D/pairs-pm.jsonl
$PY $CB/build_pm_pairs.py --candidates $D/candidates.jsonl --out $D/pairs-pmj.jsonl --judged $D/judged.jsonl
rclone copy $D gdrive:AzCall-backup/tts/dpo/avaz45-b-cands --include "pairs-*.jsonl" --include "judged.jsonl" 2>&1 | grep -v NOTICE
rclone copy training/tts/chatterbox gdrive:AzCall-backup/tts/code --include "*.py" 2>&1 | grep -v NOTICE
until out=$($K kernels push -p training/tts/kaggle/dpo_b 2>&1); echo "$(date +%H:%M) push: ${out##*$'\n'}"; [[ $out == *"successfully pushed"* || $out == *"Kernel version"* ]]; do sleep 600; done
sleep 120
while true; do st=$($K kernels status arifbabayev0520025/azcall-dpo-b 2>&1 | tail -1); case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date +%H:%M) dpo-b kernel: $st"; break;; esac; sleep 300; done
R=gdrive:AzCall-backup/tts/runs/az-t3-v4-dpo-b; REF=work/tts-eval/suite/chatterbox-v4-dpo-i/synth
for ck in best step-100; do
  name=avaz-45-dpo-b; [ $ck = step-100 ] && name=avaz-45-dpo-b-s100; C=~/AzCallLocal/ckpt-$name; mkdir -p $C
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
  scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed --note "Avaz-4.5 + DPO round b ($ck): 400 new Claude sentences, PC GPU takes, Claude-judged slips" > ~/AzCallLocal/eval-$name.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log && { kill $P; pkill -f "tts_eval_suite.py --name $name"; echo "$name wanted resynth - aborted"; break; }; sleep 5; done
done
grep -E "^\| (avaz-45-dpo-b|avaz-45-dpo-b-s100|chatterbox-v4-dpo-pm-s100) " work/tts-eval/suite/leaderboard.md | cut -c1-120
echo "$(date +%H:%M) chain b done"
