#!/bin/zsh
# wait for the 3 scoring shards (started by post2.sh) and the Claude punctuation batch, then select speakers, apply the
# punctuated texts, upload the selection and launch the v5s training kernel
cd /Users/arif/Desktop/Projects/AzCall
S=~/AzCallLocal/sohbetgah; PY=work/venvs/local-ai/bin/python
while pgrep -f score_clips.py >/dev/null; do sleep 60; done
echo "$(date +%H:%M) scored: $(cat $S/scores/clips*.jsonl | wc -l) rows"
for i in {1..120}; do [ -s $S/punct.jsonl ] && break; sleep 60; done
echo "$(date +%H:%M) punctuation: $(wc -l < $S/punct.jsonl 2>/dev/null) clips"
rm -rf $S/select; $PY training/tts/select_speakers.py --scores $S/scores --out $S/select --min-agree 0.85 --min-dur 3 --max-dur 20 --min-hours 0.15 --top 300 | tee $S/select.log
python3 - <<'PY'
import json, os
S = os.path.expanduser("~/AzCallLocal/sohbetgah")
punct = {}
if os.path.exists(f"{S}/punct.jsonl"):
    punct = {r["audio"]: r["text"] for r in map(json.loads, open(f"{S}/punct.jsonl", encoding="utf-8"))}
rows = [json.loads(l) for l in open(f"{S}/select/manifest.jsonl", encoding="utf-8")]
n_p = 0
with open(f"{S}/sohbetgah-v1-select.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        text = punct.get(r["audio"], r["text"]); n_p += r["audio"] in punct
        f.write(json.dumps({"audio": r["audio"], "text": text, "speaker": "sb-" + r["speaker"], "duration": r["duration"]}, ensure_ascii=False) + "\n")
print(len(rows), "rows,", round(sum(r["duration"] for r in rows) / 3600, 1), "h,", len({r["speaker"] for r in rows}), "speakers,", n_p, "with Claude punctuation")
PY
rclone copyto $S/sohbetgah-v1-select.jsonl gdrive:AzCall-backup/prepared/sohbetgah-v1-select.jsonl 2>&1 | grep -v NOTICE
rclone copy $S/select gdrive:AzCall-backup/prepared/sohbetgah-v1-select-info --include "speakers.tsv" 2>&1 | grep -v NOTICE
source scripts/local/kaggle_env.sh
work/venvs/local-ai/bin/kaggle kernels push -p training/tts/kaggle/train_v5 2>&1 | tail -1
echo "$(date +%H:%M) training kernel pushed"
