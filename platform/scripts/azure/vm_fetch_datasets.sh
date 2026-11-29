#!/usr/bin/env bash
# Runs on azcall-data-vm. Downloads openly licensed Azerbaijani speech datasets
# from Hugging Face to the VM temp disk and copies them to Azure Blob Storage
# (azcall-data container) using the VM's managed identity. Progress is written
# to /mnt/azcall/status.log and mirrored to the container as _status.log.
set -uo pipefail

ACCOUNT="${ACCOUNT:-azcallmlstorage13197c0ed}"
CONTAINER="${CONTAINER:-azcall-data}"
ROOT=/mnt/azcall
DEST="https://${ACCOUNT}.blob.core.windows.net/${CONTAINER}"
mkdir -p "$ROOT"
cd "$ROOT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ROOT/status.log"; }

if ! command -v azcopy >/dev/null; then
  log "installing tools"
  apt-get update -qq && apt-get install -y -qq python3-venv ffmpeg >/dev/null
  curl -sSL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C /tmp
  cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/ && chmod +x /usr/local/bin/azcopy
fi
[ -d "$ROOT/venv" ] || python3 -m venv "$ROOT/venv"
"$ROOT/venv/bin/pip" install -q -U "huggingface_hub[hf_transfer]" >/dev/null
export HF_HUB_ENABLE_HF_TRANSFER=1 AZCOPY_AUTO_LOGIN_TYPE=MSI
[ -f "$ROOT/hf_token" ] && export HF_TOKEN="$(cat "$ROOT/hf_token")"

push_status() { azcopy copy "$ROOT/status.log" "$DEST/_status.log" --log-level ERROR >/dev/null 2>&1 || true; }

# name|repo|include-pattern(optional)
fetch() {
  local name="$1" repo="$2" include="${3:-}"
  if [ -f "$ROOT/done.$name" ]; then log "skip $name (done)"; return; fi
  log "download $name ($repo ${include})"
  local args=(download "$repo" --repo-type dataset --local-dir "$ROOT/data/$name")
  [ -n "$include" ] && args+=(--include "$include")
  if ! "$ROOT/venv/bin/hf" "${args[@]}" >>"$ROOT/hf.$name.log" 2>&1; then
    log "FAILED download $name (see hf.$name.log): $(tail -1 "$ROOT/hf.$name.log")"
    push_status; return
  fi
  log "upload $name ($(du -sh "$ROOT/data/$name" | cut -f1))"
  if azcopy copy "$ROOT/data/$name" "$DEST/raw/" --recursive --log-level ERROR >>"$ROOT/azcopy.$name.log" 2>&1; then
    touch "$ROOT/done.$name"; rm -rf "$ROOT/data/$name"; log "done $name"
  else
    log "FAILED upload $name"
  fi
  push_status
}

log "start"
push_status
fetch fleurs-az            google/fleurs                 "data/az_az/*"
fetch yodas3-az            espnet/yodas3                 "data/az/*"
fetch turkish-speech-issai issai/Turkish_Speech_Corpus
fetch localdoc-az-asr      LocalDoc/azerbaijani_asr
fetch fleurs-r-az          google/fleurs-r               "data/az_az/*"
# Gated sets: only succeed once access is approved on Hugging Face and
# /mnt/azcall/hf_token holds a token from the owner's account.
fetch cillegio-calls-human-140h cillegio/az-asr-calls-human-140h
fetch cillegio-calls-190h       cillegio/az-asr-calls-190h
fetch bhosai-pseudo-labelled    BHOSAI/PseudoLabelled_Azerbaijani_Voices
log "finished"
push_status
