#!/usr/bin/env bash
# Runs on the GPU VM (Standard_NC24ads_A100_v4, image microsoft-dsvm:ubuntu-hpc:2204).
# Pulls prepared data from blob to local NVMe, fine-tunes Whisper large-v3 with
# training/azure_whisper/train.py, mirrors checkpoints/logs to blob, then exports a
# CTranslate2 (faster-whisper) copy. Usage: vm_train_whisper.sh <run-name> [extra train.py args]
set -uo pipefail
RUN="${1:?run name}"; shift || true
ACCOUNT=azcallmlstorage13197c0ed
BLOB="https://${ACCOUNT}.blob.core.windows.net/azcall-data"
WORK=/mnt/azcall; DATA=$WORK/prepared; OUT=$WORK/runs/$RUN
export AZCOPY_AUTO_LOGIN_TYPE=MSI HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$WORK" "$OUT"
log() { echo "$(date -u +%FT%TZ) [$RUN] $*" | tee -a "$OUT/train-status.log"; azcopy copy "$OUT/train-status.log" "$BLOB/runs/$RUN/train-status.log" --log-level ERROR >/dev/null 2>&1 || true; }

if ! command -v azcopy >/dev/null; then
  curl -sSL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C /tmp && sudo cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/
fi
if [ ! -d "$WORK/venv" ]; then
  log "installing python environment"
  python3 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install -q -U pip
  "$WORK/venv/bin/pip" install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu124
  "$WORK/venv/bin/pip" install -q "transformers>=4.46" accelerate evaluate jiwer soundfile tensorboard \
      "huggingface_hub[hf_transfer]" ctranslate2 sentencepiece
fi

log "pulling prepared data"
azcopy copy "$BLOB/prepared/*" "$DATA/" --recursive --log-level ERROR >/dev/null 2>&1
azcopy copy "$BLOB/raw/owner-voice-v1" "$DATA/" --recursive --log-level ERROR >/dev/null 2>&1 || true
MANIFESTS=()
for m in "$DATA"/*/manifest.jsonl; do MANIFESTS+=(--manifest "$m"); log "manifest $(basename "$(dirname "$m")"): $(wc -l < "$m") rows"; done

# Background mirror of checkpoints and TensorBoard logs.
( while true; do sleep 900; azcopy sync "$OUT" "$BLOB/runs/$RUN" --recursive --log-level ERROR >/dev/null 2>&1; done ) &
MIRROR=$!

log "training start"
"$WORK/venv/bin/python" "$WORK/train.py" "${MANIFESTS[@]}" --audio-root "$DATA" --output-dir "$OUT" "$@" \
  > "$OUT/train.log" 2>&1
STATUS=$?
log "training exit $STATUS: $(tail -1 "$OUT/train.log")"

if [ -d "$OUT/final" ]; then
  log "exporting CTranslate2 model"
  "$WORK/venv/bin/ct2-transformers-converter" --model "$OUT/final" --output_dir "$OUT/final-ct2" \
    --copy_files tokenizer.json preprocessor_config.json --quantization float16 >>"$OUT/train.log" 2>&1
fi
kill $MIRROR 2>/dev/null
azcopy sync "$OUT" "$BLOB/runs/$RUN" --recursive --log-level ERROR >/dev/null 2>&1
log "done"
