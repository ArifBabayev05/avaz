#!/bin/zsh
# Whenever the Colab run exports a new best/ checkpoint (export.json step changes), pull it and synthesise the
# test sentences on this Mac with the owner's voice. Usage: tts_watch_best.sh az-t3-v1
# The 2 GB safetensors reaches Drive minutes AFTER the small export.json (FUSE write-back): wait, then verify that the
# weights really changed (md5) before sampling, otherwise "new best" samples are the previous weights (seen on v2c and v3).
cd "$(dirname "$0")/../.."
RUN=${1:-az-t3-v1}; LAST=$(cat work/tts-eval/.last-step-$RUN 2>/dev/null || echo 0)
LASTSUM=$(cat work/tts-eval/.last-sum-$RUN 2>/dev/null || echo none)
CKPT="work/tts-eval/ckpt-$RUN-best"
while true; do
  STEP=$(~/.local/bin/rclone cat "gdrive:AzCall-backup/tts/runs/$RUN/best/export.json" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('step', 0))" 2>/dev/null || echo 0)
  if [ "$STEP" -gt "$LAST" ] 2>/dev/null; then
    echo "$(date +%T) new best step $STEP (waiting 4 min for the weights to land on Drive)"
    sleep 240
    ~/.local/bin/rclone copy "gdrive:AzCall-backup/tts/runs/$RUN/best" "$CKPT" --checksum 2>&1 | grep -v NOTICE || true
    SUM=$(md5 -q "$CKPT"/*.safetensors 2>/dev/null | head -1)
    if [ "$SUM" = "$LASTSUM" ]; then
      echo "$(date +%T) step $STEP: weights unchanged on Drive (md5 $SUM) - retry in 5 min"; sleep 300; continue
    fi
    zsh scripts/local/tts_sample_best.sh "$RUN" "$RUN-step$STEP" 2>&1 | grep -E '"wer_mean"' | cut -c1-200
    echo "$STEP" > "work/tts-eval/.last-step-$RUN"; echo "$SUM" > "work/tts-eval/.last-sum-$RUN"; LAST=$STEP; LASTSUM=$SUM
  fi
  sleep 600
done
