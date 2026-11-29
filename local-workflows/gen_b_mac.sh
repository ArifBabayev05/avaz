#!/bin/zsh
# DPO round b takes on the Mac (MPS): the home PC hard-resets under sustained GPU load and Kaggle's weekly GPU quota is used
# up (2026-10-16). Resumes gen_candidates.py from Drive tts/dpo/avaz45-b-cands (666 takes made on the PC), uploads the result.
# Needs the Apple-GPU lock (scripts/local/with_mps_lock.sh): the Mac demo's tts-server is stopped first (the studio is on the PC).
cd /Users/arif/Desktop/Projects/AzCall
D=$HOME/AzCallLocal/dpo-b-cands; mkdir -p $D
rclone copy gdrive:AzCall-backup/tts/dpo/avaz45-b-cands $D --exclude "*.wav" --transfers 16 2>&1 | grep -v NOTICE
echo "$(date +%T) resume from $(wc -l < $D/candidates.jsonl) takes"
[ -f $HOME/AzCallLocal/demo/run/tts.pid ] && { P=$(cat $HOME/AzCallLocal/demo/run/tts.pid); pkill -TERM -P $P; kill -TERM $P; rm -f $HOME/AzCallLocal/demo/run/tts.pid; echo "mac tts-server stopped"; sleep 10; }
cd training/tts/chatterbox
OMP_NUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=1 TQDM_DISABLE=1 ../../../scripts/local/with_mps_lock.sh ../../../work/venvs/local-ai/bin/python gen_candidates.py \
  --ckpt $HOME/AzCallLocal/ckpt-az-t3-v4-dpo-pm-s100 --out $D --sentences $D/sentences.txt --n 6 \
  --exaggeration 0.5 --cfg-weight 0.5 --temperature 0.8 --device mps --repetition-guard relaxed \
  --ref arif=/Users/arif/Desktop/Projects/AzCall/work/tts-data/chatterbox-v1/refs/arif.wav \
  --stt-model /Users/arif/Desktop/Projects/AzCall/work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16 \
  --stt-device cpu --stt-threads 4 --stt-compute int8 --score-workers 2 --no-mos > $HOME/AzCallLocal/gen_b_mac.gen.log 2>&1
echo "$(date +%T) gen exit $? : $(wc -l < $D/candidates.jsonl) takes"
rclone copy $D gdrive:AzCall-backup/tts/dpo/avaz45-b-cands --exclude "*.wav" --transfers 16 2>&1 | grep -v NOTICE
echo "$(date +%T) GEN_B_MAC_DONE"
