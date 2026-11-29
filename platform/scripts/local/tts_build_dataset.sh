#!/bin/zsh
# After clip scoring: select clean speakers -> build the Chatterbox dataset -> pack -> upload to Google Drive.
set -e
cd "$(dirname "$0")/../.."
P=work/venvs/local-ai/bin/python
NAME=${1:-chatterbox-v1}
until [ "$(grep -l '"done": true' work/tts-data/score_shard*.log 2>/dev/null | wc -l)" -ge 4 ]; do sleep 60; done
echo "$(date +%T) scoring done"
$P training/tts/select_speakers.py --scores work/tts-data/scores --out work/tts-data/tts-v1 \
  --min-ovrl 2.6 --max-dur 30 --within 0.55 --across 0.45 --min-hours 0 --top 100000
$P training/tts/chatterbox/prepare_data.py --manifest work/tts-data/tts-v1/manifest.jsonl \
  --manifest work/tts-data/owner-voice-v1/manifest.jsonl --root work/tts-data --out work/tts-data/$NAME \
  --max-dur 30 --keep-all arif --workers 4 --pack
ls -la work/tts-data/$NAME.tar; cat work/tts-data/$NAME/stats.json | head -12
echo "$(date +%T) uploading"
~/.local/bin/rclone copy work/tts-data/$NAME.tar gdrive:AzCall-backup/tts/data/ --drive-chunk-size 64M --retries 10 --low-level-retries 20
~/.local/bin/rclone lsl gdrive:AzCall-backup/tts/data/
echo "$(date +%T) DATASET_READY"
