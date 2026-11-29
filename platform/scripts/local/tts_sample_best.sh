#!/bin/zsh
# Pull the latest best/ T3 checkpoint of a Colab run from Drive and synthesise the test sentences on this Mac
# with the owner's voice (STT-proxy WER included; exaggeration 0.3 / cfg 0.5 = best v1 settings). Usage: scripts/local/tts_sample_best.sh az-t3-v1 [tag]
set -e
cd "$(dirname "$0")/../.."
RUN=${1:-az-t3-v1}; TAG=${2:-$RUN-best}
# --checksum: best/ rewrites a same-size safetensors in place; size+modtime made rclone skip it and every "new best" was sampled with stale weights
~/.local/bin/rclone copy "gdrive:AzCall-backup/tts/runs/$RUN/best" "work/tts-eval/ckpt-$RUN-best" --checksum 2>&1 | grep -v NOTICE || true
cat "work/tts-eval/ckpt-$RUN-best/export.json" | head -5
work/venvs/local-ai/bin/python training/tts/chatterbox/synth_local.py --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav \
  --ckpt "work/tts-eval/ckpt-$RUN-best" --language-token az --out "work/tts-eval/$TAG" --device auto --exaggeration 0.3 --cfg-weight 0.5 \
  --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16 2>&1 | grep -vE "Warning|warn|deprecat|pkuseg|forcing EOS" | tail -4
