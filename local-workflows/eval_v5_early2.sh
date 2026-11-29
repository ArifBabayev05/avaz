#!/bin/zsh
# Early look at Avaz-5: the home PC synthesises the eval suite with the run's current best/ (scripts/pc/suite_synth.sh,
# uploaded to Drive runs/az-t3-v5s/suite-synth/s<step>-pc); this scores it here as avaz-5-s<step>.
cd /Users/arif/Desktop/Projects/AzCall
until ssh -o ConnectTimeout=20 azpc 'grep -q S_EARLY_DONE ~/azcall/logs/seq2.log' 2>/dev/null; do sleep 60; done
S=$(ssh azpc 'grep -o "S_EARLY_DONE s[0-9]*" ~/azcall/logs/seq2.log | tail -1 | cut -d" " -f2')
name=avaz-5-$S; C=~/AzCallLocal/ckpt-$name; mkdir -p $C
R=gdrive:AzCall-backup/tts/runs/az-t3-v5s; REF=work/tts-eval/suite/chatterbox-v4-dpo-i/synth
rclone copy $R/best $C --checksum 2>&1 | grep -v NOTICE
for f in ~/AzCallLocal/ckpt-az-t3-v4-dpo-pm-s100/*; do b=$(basename $f); [ -e $C/$b ] || ln -s $f $C/$b; done
for call in test dialogue long-p0 long-p1 long-p2 probe-s0 probe-s1; do
  D=work/tts-eval/suite/$name/synth/$call; mkdir -p $D
  rclone copy $R/suite-synth/$S-pc/$call $D 2>&1 | grep -v NOTICE
  cp $REF/$call/sentences.txt $D/sentences.txt
  python3 -c "
import json; k=json.load(open('$REF/$call/suite_settings.json')); f=k['flags']; f[f.index('--ckpt')+1]='$C'; json.dump(k,open('$D/suite_settings.json','w'),indent=1)"
  echo "$call rows=$(wc -l < $D/results.jsonl 2>/dev/null)"
done
scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed --note "Avaz-5 early ($S of 2000), Söhbətgah SFT, synthesised on the home PC" > ~/AzCallLocal/eval-$name.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log && { kill $P; pkill -f "tts_eval_suite.py --name $name"; echo "wanted resynth - aborted"; break; }; sleep 5; done
grep -E "^\| ($name|chatterbox-v4-dpo-pm-s100|chatterbox-v4-lex) " work/tts-eval/suite/leaderboard.md | cut -c1-160
echo "$(date +%H:%M) early eval done"
