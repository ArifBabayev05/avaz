#!/bin/zsh
# Inference-parameter sweep for a checkpoint: exaggeration x cfg_weight -> WER (STT proxy) + prosody proxies vs real speech.
# Usage: tts_sweep.sh <ckpt dir> <tag>
set -e; cd "$(dirname "$0")/../.."
CK=$1; TAG=$2; P=work/venvs/local-ai/bin/python
for ex in 0.3 0.5; do for cfg in 0.3 0.5; do
  OUT=work/tts-eval/$TAG-ex$ex-cfg$cfg
  [ -f $OUT/results.jsonl ] || $P training/tts/chatterbox/synth_local.py --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav --ckpt "$CK" \
     --language-token az --out $OUT --device auto --exaggeration $ex --cfg-weight $cfg \
     --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16 > $OUT.log 2>&1 || true
  W=$(grep -o '"wer_mean": [0-9.]*' $OUT.log | tail -1); PR=$($P training/tts/prosody_stats.py --wavs $OUT/arif --results $OUT/results.jsonl 2>/dev/null | tail -1)
  echo "ex=$ex cfg=$cfg $W $PR"
done; done
echo SWEEP_DONE
