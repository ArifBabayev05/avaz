#!/bin/bash
# Eval-suite synthesis on the home GPU PC (the same 7 calls and flags as the Kaggle kernels' suite cells = the Mac's
# scripts/local/tts_eval_suite.py baseline profile + relaxed guard), so the Mac only scores. Run it under gpu_yield.sh.
# Usage: suite_synth.sh <ckpt dir (T3 safetensors + tokenizer json)> <out dir>   -> <out>/<call>/{results.jsonl, arif/*.wav}
# Needs ~/azcall/eval/<call>/sentences.txt (Drive tts/dpo-eval-sentences).
set -u
CK=$1; OUT=$2
A=$HOME/azcall
NV=$($A/venv/bin/python -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))')
export HF_HOME=$A/hf LD_LIBRARY_PATH=/usr/lib/wsl/lib:$NV/cublas/lib:$NV/cudnn/lib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1
BASE=$(ls -d $A/hf/hub/models--ResembleAI--chatterbox/snapshots/*/ | head -1)
[ -d $A/eval/test ] || $A/bin/rclone copy gdrive:AzCall-backup/tts/dpo-eval-sentences $A/eval --stats 0
cd $A/repo/training/tts/chatterbox
for cs in test:0 dialogue:0 long-p0:0 long-p1:0 long-p2:0 probe-s0:0 probe-s1:1; do
  call=${cs%:*}; seed=${cs#*:}; o=$OUT/$call
  [ -f $o/results.jsonl ] && continue
  retries=4; [[ $call == probe* ]] && retries=0
  mkdir -p $o
  $A/venv/bin/python synth_local.py --ref arif=$A/repo/work/tts-data/chatterbox-v1/refs/arif.wav --ckpt "$CK" --model-dir "$BASE" \
    --language-token az --device cuda --exaggeration 0.5 --cfg-weight 0.5 --temperature 0.8 --tempo 1.0 --seed $seed \
    --retries $retries --best-of 1 --repetition-guard relaxed --lead-ms 0 --sentences $A/eval/$call/sentences.txt --out $o \
    > $o/synth.log 2>&1
  echo "$(date +%T) $call exit $? rows $(wc -l < $o/results.jsonl 2>/dev/null)"
done
echo SUITE_SYNTH_DONE
