#!/bin/zsh
# Avaz-6: round-4 scores (home PC) + rounds 1-3 scores (Mac) -> speaker selection -> sohbetgah-v2-select.jsonl (Claude
# punctuation where available) -> wait for the round-4 audio tar on Drive -> Kaggle azcall-train-v6 -> score the
# checkpoints (suite WER + Claude slip judge) and register them in the A/B page.
cd /Users/arif/Desktop/Projects/AzCall
source scripts/local/kaggle_env.sh
K=work/venvs/local-ai/bin/kaggle; PY=work/venvs/local-ai/bin/python; S=~/AzCallLocal/sohbetgah
log() { echo "$(date +%H:%M) $*"; }
until ssh -o ConnectTimeout=20 azpc '! pgrep -f "[s]core_clips.py" >/dev/null && ls ~/azcall/sohbetgah/r4/scores/clips.shard1.jsonl >/dev/null'; do sleep 300; done
log "PC scoring done"
ssh azpc '~/azcall/bin/rclone copy ~/azcall/sohbetgah/r4/scores gdrive:AzCall-backup/prepared/sohbetgah-v1-scores-r4 --stats 0' 2>&1 | grep -v NOTICE
rm -rf $S/scores-all; mkdir -p $S/scores-all; cp $S/scores/clips.shard*.jsonl $S/scores/embeddings.shard*.npy $S/scores-all/
rclone copy gdrive:AzCall-backup/prepared/sohbetgah-v1-scores-r4 $S/scores-r4 --include "clips.*" --include "embeddings.*" 2>&1 | grep -v NOTICE
for f in $S/scores-r4/clips.shard*.jsonl $S/scores-r4/embeddings.shard*.npy; do b=$(basename $f); cp $f $S/scores-all/${b/shard/r4shard}; done
log "scores: $(cat $S/scores-all/clips*.jsonl | wc -l) clips"
rm -rf $S/select2; $PY training/tts/select_speakers.py --scores $S/scores-all --out $S/select2 --min-agree 0.85 --min-dur 3 --max-dur 20 --min-hours 0.15 --top 400 | tail -5
python3 - <<'PYEOF'
import json, os
S = os.path.expanduser("~/AzCallLocal/sohbetgah")
punct = {r["audio"]: r["text"] for r in map(json.loads, open(f"{S}/punct.jsonl", encoding="utf-8"))} if os.path.exists(f"{S}/punct.jsonl") else {}
rows = [json.loads(l) for l in open(f"{S}/select2/manifest.jsonl", encoding="utf-8")]
n_p = 0
with open(f"{S}/sohbetgah-v2-select.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        text = punct.get(r["audio"], r["text"]); n_p += r["audio"] in punct
        f.write(json.dumps({"audio": r["audio"], "text": text, "speaker": "sb-" + r["speaker"], "duration": r["duration"]}, ensure_ascii=False) + "\n")
print(len(rows), "rows,", round(sum(r["duration"] for r in rows) / 3600, 1), "h,", len({r["speaker"] for r in rows}), "speakers,", n_p, "with Claude punctuation")
PYEOF
rclone copyto $S/sohbetgah-v2-select.jsonl gdrive:AzCall-backup/prepared/sohbetgah-v2-select.jsonl 2>&1 | grep -v NOTICE
until rclone lsl gdrive:AzCall-backup/prepared/ 2>/dev/null | grep -q "13163724800 .*sohbetgah-v1-audio-.*pc.tar"; do sleep 300; done
log "round-4 tar on Drive"
rclone copy training/tts/chatterbox gdrive:AzCall-backup/tts/code --include "*.py" 2>&1 | grep -v NOTICE
until out=$($K kernels push -p training/tts/kaggle/train_v6 2>&1); log "push: ${out##*$'\n'}"; [[ $out == *"successfully pushed"* || $out == *"Kernel version"* ]]; do sleep 600; done
sleep 300
while true; do st=$($K kernels status arifbabayev0520025/azcall-train-v6 2>&1 | tail -1); case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) log "train-v6: $st"; break;; esac; sleep 600; done
R=gdrive:AzCall-backup/tts/runs/az-t3-v6; REF=work/tts-eval/suite/chatterbox-v4-dpo-i/synth; names=()
for step in 500 1000 1500 2000; do
  name=avaz-6-s$step; C=~/AzCallLocal/ckpt-$name; mkdir -p $C
  rclone copy $R/s$step $C 2>&1 | grep -v NOTICE
  [ -f $C/t3_mtl23ls_v2.safetensors ] || { log "no s$step"; continue; }
  for f in ~/AzCallLocal/ckpt-az-t3-v4-dpo-pm-s100/*; do b=$(basename $f); [ -e $C/$b ] || ln -s $f $C/$b; done
  for call in test dialogue long-p0 long-p1 long-p2 probe-s0 probe-s1; do
    D=work/tts-eval/suite/$name/synth/$call; mkdir -p $D
    rclone copy $R/suite-synth/s$step/$call $D 2>&1 | grep -v NOTICE
    cp $REF/$call/sentences.txt $D/sentences.txt
    python3 -c "
import json; k=json.load(open('$REF/$call/suite_settings.json')); f=k['flags']; f[f.index('--ckpt')+1]='$C'; json.dump(k,open('$D/suite_settings.json','w'),indent=1)"
  done
  scripts/local/tts_eval_suite.sh --name $name --ckpt $C --profile baseline --repetition-guard relaxed --note "Avaz-6 step $step: Avaz-5 s1250 + Söhbətgah rounds 1-4 (~270 h), LR 3e-6" > ~/AzCallLocal/eval-$name.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do grep -q "waiting for the MPS lock" ~/AzCallLocal/eval-$name.log && { kill $P; pkill -f "tts_eval_suite.py --name $name"; log "$name wanted resynth - aborted"; break; }; sleep 5; done
  names+=($name)
done
$PY scripts/local/judge_suite_claude.py chatterbox-v4-dpo-pm-s100 avaz-5-s1250 ${names[@]} 2>&1 | tail -8
log "v6 judged"
