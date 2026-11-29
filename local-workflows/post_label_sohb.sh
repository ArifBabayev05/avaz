#!/bin/zsh
# After the Kaggle labeller packed prepared/sohbetgah-v1-audio.tar: score clips (SNR, DNSMOS, ECAPA) on the Mac, cluster
# speakers (host vs guests, merged across episodes), write prepared/sohbetgah-v1-select.jsonl and start the v5s training kernel.
set -e
cd /Users/arif/Desktop/Projects/AzCall
S=~/AzCallLocal/sohbetgah; PY=work/venvs/local-ai/bin/python
mkdir -p $S/data $S/scores $S/select
for t in $(rclone lsf gdrive:AzCall-backup/prepared/ 2>/dev/null | grep -E "^sohbetgah-v1-audio.*\.tar$"); do
  rclone copyto gdrive:AzCall-backup/prepared/$t $S/sohb.tar 2>&1 | grep -v NOTICE || true
  tar -xf $S/sohb.tar -C $S/data && rm -f $S/sohb.tar
done
cat $S/data/sohbetgah-v1/manifest.*.jsonl | python3 -c "
import sys,json
for l in sys.stdin:
    try: r=json.loads(l)
    except ValueError: continue
    if not r.get('skipped'): print(json.dumps(r,ensure_ascii=False))" > $S/all.jsonl
echo "$(date +%H:%M) clips: $(wc -l < $S/all.jsonl)"
for k in 0 1 2 3; do
  $PY training/tts/score_clips.py --manifest $S/all.jsonl --root $S/data --out $S/scores --dnsmos --shards 4 --shard $k --threads 2 > $S/score$k.log 2>&1 &
done
wait
echo "$(date +%H:%M) scored"
$PY training/tts/select_speakers.py --scores $S/scores --out $S/select --min-agree 0.85 --min-dur 3 --max-dur 20 --min-hours 0.3 --top 60 | tee $S/select.log
python3 - <<'PY'
import json, os
S = os.path.expanduser("~/AzCallLocal/sohbetgah")
rows = [json.loads(l) for l in open(f"{S}/select/manifest.jsonl", encoding="utf-8")]
with open(f"{S}/sohbetgah-v1-select.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"audio": r["audio"], "text": r["text"], "speaker": "sb-" + r["speaker"], "duration": r["duration"]}, ensure_ascii=False) + "\n")
print(len(rows), "rows,", round(sum(r["duration"] for r in rows) / 3600, 1), "h")
PY
rclone copyto $S/sohbetgah-v1-select.jsonl gdrive:AzCall-backup/prepared/sohbetgah-v1-select.jsonl 2>&1 | grep -v NOTICE || true
rclone copy $S/select gdrive:AzCall-backup/prepared/sohbetgah-v1-select-info --include "speakers.tsv" 2>&1 | grep -v NOTICE || true
source scripts/local/kaggle_env.sh
work/venvs/local-ai/bin/kaggle kernels push -p training/tts/kaggle/train_v5 2>&1 | tail -1
echo "$(date +%H:%M) training kernel pushed"
