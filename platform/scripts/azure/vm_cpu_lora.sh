#!/bin/bash
# CPU LoRA fine-tuning run on a fresh Ubuntu VM (managed identity with blob access).
# Usage: sudo RUN=<name> EXCLUDE="<source dirs to skip>" [RESUME=1] bash vm_cpu_lora.sh [extra train.py args]
set -uo pipefail
export AZCOPY_AUTO_LOGIN_TYPE=MSI TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$(( $(nproc) - 4 ))
B=https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data
W=/mnt/azcall; OUT=$W/runs/$RUN; mkdir -p $W/data $OUT; cd $W
log() { echo "$(date -u +%FT%TZ) $*" >> $OUT/status.log; azcopy copy $OUT/status.log "$B/runs/$RUN/status.log" --log-level ERROR >/dev/null 2>&1; }
command -v azcopy >/dev/null || { curl -sSL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C /tmp && cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/; }
log "setup"
apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
[ -d venv ] || { python3 -m venv venv; venv/bin/pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu; venv/bin/pip install -q transformers accelerate evaluate jiwer peft soundfile tensorboard; }
azcopy copy "$B/code/train/train.py" . --log-level ERROR >/dev/null
# RESUME=1: the VM was stopped mid-run; keep the data already on disk and continue train.py from the newest checkpoint.
if [ "${RESUME:-0}" = 1 ] && [ -d data/localdoc-az-asr ]; then
  log "resume: data kept"
else
  log "pulling data"
  # INCLUDE: space-separated prepared sources to pull in addition to the defaults (e.g. voa-pseudo-v1).
  azcopy copy "$B/prepared/*" data/ --recursive --exclude-path "voa-pseudo-v1;voa-archive-v1" --log-level ERROR >/dev/null
  for extra in ${INCLUDE:-}; do azcopy copy "$B/prepared/$extra" data/ --recursive --exclude-pattern "manifest.shard*" --log-level ERROR >/dev/null; done
fi
# BASE_BLOB: start from a merged model stored in blob models/ instead of the Hub checkpoint.
MODEL=LocalDoc/azerbaijani-whisper-turbo
if [ -n "${BASE_BLOB:-}" ]; then [ -f $W/$BASE_BLOB/config.json ] || azcopy copy "$B/models/$BASE_BLOB" $W/ --recursive --log-level ERROR >/dev/null; MODEL=$W/$BASE_BLOB; fi
[ -d data/owner-voice-v1 ] || azcopy copy "$B/raw/owner-voice-v1" data/ --recursive --log-level ERROR >/dev/null
RESUME_ARG=(); [ "${RESUME:-0}" = 1 ] && RESUME_ARG=(--resume)
M=()
for m in data/*/manifest.jsonl; do
  d=$(basename "$(dirname "$m")"); skip=0
  for e in ${EXCLUDE:-}; do [ "$d" = "$e" ] && skip=1; done
  [ $skip = 1 ] && { log "excluded $d"; continue; }
  M+=(--manifest "$m")
done
log "manifests: ${#M[@]}"
( while true; do sleep 600; azcopy sync $OUT "$B/runs/$RUN" --recursive --log-level ERROR >/dev/null 2>&1; done ) &
log "training start"
venv/bin/python train.py "${M[@]}" --audio-root $W/data --model "$MODEL" "$@" "${RESUME_ARG[@]}" --output-dir $OUT >> $OUT/train.log 2>&1
log "training exit $? $(tail -1 $OUT/train.log)"
azcopy sync $OUT "$B/runs/$RUN" --recursive --log-level ERROR >/dev/null 2>&1
log "done"
# Release the VM once results are safely in blob.
META=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute?api-version=2021-02-01")
ID=$(echo "$META" | python3 -c "import json,sys;print(json.load(sys.stdin)['resourceId'])")
TOKEN=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https://management.azure.com/" | python3 -c "import json,sys;print(json.load(sys.stdin)['access_token'])")
curl -s -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Length: 0" "https://management.azure.com${ID}/deallocate?api-version=2024-07-01"
