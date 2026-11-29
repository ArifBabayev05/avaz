#!/bin/zsh
# Wait until a Colab run exports best/ to Drive, pull it outside iCloud (~/AzCallLocal), then judge it with the eval
# suite (same protocol as the chatterbox-v4-relaxed leaderboard row: baseline profile + relaxed guard) and publish it to
# the owner's blind A/B. Usage: tts_watch_eval.sh az-t3-v4-dpo-r chatterbox-v4-dpo-r
cd "$(dirname "$0")/../.."
RUN=${1:?run}; NAME=${2:?name}; DST=~/AzCallLocal/ckpt-$RUN-best
until ~/.local/bin/rclone cat "gdrive:AzCall-backup/tts/runs/$RUN/best/export.json" >/dev/null 2>&1; do sleep 300; done
echo "$(date +%T) $RUN/best exported; waiting 10 min for the weights to finish uploading"; sleep 600
for i in 1 2 3; do ~/.local/bin/rclone copy "gdrive:AzCall-backup/tts/runs/$RUN/best" "$DST" --checksum --exclude ".locks/**" 2>&1 | grep -v NOTICE; sleep 60; done
ls -l "$DST"; md5 -q "$DST"/*.safetensors
scripts/local/tts_eval_suite.sh --name "$NAME" --ckpt "$DST" --profile baseline --repetition-guard relaxed \
  --note "Colab run $RUN pulled $(date +%F)"
tail -5 work/tts-eval/suite/leaderboard.md
