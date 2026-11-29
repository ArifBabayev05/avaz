#!/bin/bash
# Fusion-teacher pseudo-label loop for one labeling VM. Pulls new YouTube audio from blob every 15 min,
# runs one labeler per shard (progress is shared across VMs through the shard manifests in blob, so any
# number of machines can work on the same shards; REVERSE=1 makes this machine eat shards from the end),
# then pushes clips + manifests back. Expects /tmp/azcall-pkg.tgz, /tmp/pseudo_label_fusion.py, /tmp/pl.env.
# Usage: sudo SHARDS="0 1 2 3" THREADS=4 REVERSE=0 bash vm_pseudo_label_loop.sh
export AZCOPY_AUTO_LOGIN_TYPE=MSI; B=https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data
DATASET=youtube-az-v1; SHARDS="${SHARDS:-0 1 2 3 4 5 6 7}"; THREADS="${THREADS:-4}"; REV=(); [ "${REVERSE:-0}" = 1 ] && REV=(--reverse)
W=/mnt/pl; mkdir -p $W/raw $W/models $W/engine $W/out/$DATASET && cd $W
apt-get update -qq && apt-get install -y -qq python3-venv ffmpeg >/dev/null
command -v azcopy >/dev/null || { curl -sSL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C /tmp && cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/; }
[ -d venv ] || { python3 -m venv venv; venv/bin/pip install -q faster-whisper soundfile numpy certifi cryptography av webrtcvad-wheels requests; }
tar -xzf /tmp/azcall-pkg.tgz -C $W/engine 2>/dev/null; cp /tmp/pseudo_label_fusion.py $W/
for pair in "soup:azcall-asr-soup-v1v2-ct2-float16" "v1:azcall-asr-cpu-lora-v1-checkpoint-600-ct2-float16" "v2:azcall-asr-cpu-lora-v2-checkpoint-600-ct2-float16" "base:ct2-turbo"; do
  n=${pair%%:*}; src=${pair#*:}; [ -f models/$n/model.bin ] || { mkdir -p models/$n; azcopy copy "$B/models/$src/*" models/$n/ --recursive --log-level ERROR >/dev/null; }
done
set -a; source /tmp/pl.env; set +a
export PYTHONPATH=$W/engine
while true; do
  azcopy sync "$B/raw/youtube-az/audio" $W/raw --recursive --log-level ERROR >/dev/null 2>&1
  echo "$(date -u +%FT%TZ) raw files: $(ls $W/raw | wc -l)" >> $W/status.log
  PIDS=()
  for s in $SHARDS; do
    venv/bin/python pseudo_label_fusion.py --inputs "$W/raw/*" --out $W/out --dataset $DATASET --shard $s --shards 8 --threads $THREADS --effort low \
      --remote-manifests "$B/prepared/$DATASET" "${REV[@]}" >> $W/worker$s.log 2>&1 & PIDS+=($!)
  done
  # Push progress every 10 min while the workers run so other machines skip finished files.
  ( while kill -0 "${PIDS[0]}" 2>/dev/null; do sleep 600; azcopy sync $W/out/$DATASET "$B/prepared/$DATASET" --recursive --exclude-path "remote" --log-level ERROR >/dev/null 2>&1; done ) &
  wait "${PIDS[@]}"
  azcopy sync $W/out/$DATASET "$B/prepared/$DATASET" --recursive --exclude-path "remote" --log-level ERROR >/dev/null 2>&1
  cat $W/out/$DATASET/manifest.shard*.jsonl 2>/dev/null | python3 -c "import json,sys;r=[json.loads(l) for l in sys.stdin];print(round(sum(x.get('duration',0) for x in r)/3600,1),'h kept locally')" >> $W/status.log
  [ -f $W/STOP ] && break
  sleep 900
done
