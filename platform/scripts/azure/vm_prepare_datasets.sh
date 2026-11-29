#!/usr/bin/env bash
# Runs on azcall-data-vm: pulls raw datasets from blob, builds 16 kHz FLAC clips and
# manifests with training/azure_whisper/prepare_sources.py, and pushes them to
# azcall-data/prepared/. Progress goes to /mnt/azcall/status.log and _status.log.
set -uo pipefail
ROOT=/mnt/azcall
DEST="https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data"
export AZCOPY_AUTO_LOGIN_TYPE=MSI
log() { echo "$(date -u +%FT%TZ) [prepare] $*" | tee -a "$ROOT/status.log"; }
push_status() { azcopy copy "$ROOT/status.log" "$DEST/_status.log" --log-level ERROR >/dev/null 2>&1 || true; }

"$ROOT/venv/bin/pip" install -q pyarrow soundfile numpy >/dev/null 2>&1
for SOURCE in "$@"; do
  if [ -f "$ROOT/prepared.$SOURCE" ]; then log "skip $SOURCE"; continue; fi
  log "pull raw $SOURCE"
  mkdir -p "$ROOT/raw"
  azcopy copy "$DEST/raw/$SOURCE" "$ROOT/raw/" --recursive --exclude-path ".cache" --log-level ERROR >/dev/null 2>&1
  log "prepare $SOURCE"
  if "$ROOT/venv/bin/python" "$ROOT/prepare_sources.py" --raw "$ROOT/raw" --out "$ROOT/prepared" --source "$SOURCE" >>"$ROOT/prepare.$SOURCE.log" 2>&1; then
    log "$(tail -1 "$ROOT/prepare.$SOURCE.log")"
    azcopy copy "$ROOT/prepared/$SOURCE" "$DEST/prepared/" --recursive --log-level ERROR >/dev/null 2>&1 \
      && touch "$ROOT/prepared.$SOURCE" && rm -rf "$ROOT/raw/$SOURCE" "$ROOT/prepared/$SOURCE" && log "uploaded prepared $SOURCE"
  else
    log "FAILED prepare $SOURCE: $(tail -1 "$ROOT/prepare.$SOURCE.log")"
  fi
  push_status
done
rm -rf "$ROOT/prepared/_yodas_extract"
log "prepare finished"
push_status
