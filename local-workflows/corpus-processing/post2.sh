#!/bin/zsh
# Re-run the 3 crashed scoring shards (staggered: concurrent speechbrain ECAPA fetches race on a symlink), select speakers
# with guest-friendly gates, upload the selection and launch the training kernel.
set -e
cd /Users/arif/Desktop/Projects/AzCall
S=~/AzCallLocal/sohbetgah; PY=work/venvs/local-ai/bin/python
for k in 0 1 3; do
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 $PY training/tts/score_clips.py --manifest $S/all.jsonl --root $S/data --out $S/scores --dnsmos --shards 4 --shard $k --threads 2 > $S/score$k.log 2>&1 &
  sleep 40
done
wait
echo "$(date +%H:%M) scored: $(cat $S/scores/clips*.jsonl | wc -l) rows"
rm -rf $S/select; $PY training/tts/select_speakers.py --scores $S/scores --out $S/select --min-agree 0.85 --min-dur 3 --max-dur 20 --min-hours 0.15 --top 300 | tee $S/select.log
python3 - <<'PY'
import json, os
S = os.path.expanduser("~/AzCallLocal/sohbetgah")
rows = [json.loads(l) for l in open(f"{S}/select/manifest.jsonl", encoding="utf-8")]
with open(f"{S}/sohbetgah-v1-select.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"audio": r["audio"], "text": r["text"], "speaker": "sb-" + r["speaker"], "duration": r["duration"]}, ensure_ascii=False) + "\n")
print(len(rows), "rows,", round(sum(r["duration"] for r in rows) / 3600, 1), "h,", len({r["speaker"] for r in rows}), "speakers")
PY
rclone copyto $S/sohbetgah-v1-select.jsonl gdrive:AzCall-backup/prepared/sohbetgah-v1-select.jsonl 2>&1 | grep -v NOTICE || true
rclone copy $S/select gdrive:AzCall-backup/prepared/sohbetgah-v1-select-info --include "speakers.tsv" 2>&1 | grep -v NOTICE || true
source scripts/local/kaggle_env.sh
work/venvs/local-ai/bin/kaggle kernels push -p training/tts/kaggle/train_v5 2>&1 | tail -1
echo "$(date +%H:%M) training kernel pushed"
