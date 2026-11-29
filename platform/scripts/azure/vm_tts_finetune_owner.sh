#!/bin/bash
# Fine-tune Qwen3-TTS (12Hz) on the owner's recorded voice, on CPU (no GPU quota).
# Steps: resample owner clips to 24 kHz -> codec-tokenize (prepare_data.py, cpu) -> patch sft_12hz.py for
# CPU (fp32, sdpa, no bf16) -> train -> upload checkpoints to blob models/qwen3-tts-owner/.
# Usage (on /mnt/eval): INIT_MODEL=<hf id or dir> SPEAKER=arif bash vm_tts_finetune_owner.sh
set -uo pipefail
export AZCOPY_AUTO_LOGIN_TYPE=MSI HF_TOKEN=$(cat /mnt/azcall/hf_token 2>/dev/null)
B=https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data
cd /mnt/eval; V=/mnt/eval/ttsvenv; W=/mnt/eval/tts-owner; mkdir -p $W/audio24 $W/out
INIT_MODEL="${INIT_MODEL:-ughurabbasov/qwen3-tts-azerbaijani-female}"; SPEAKER="${SPEAKER:-arif}"
log() { echo "$(date -u +%FT%TZ) $*" >> $W/status.log; }
$V/bin/pip install -q librosa accelerate tensorboard soundfile >/dev/null 2>&1
log "resample + jsonl"
$V/bin/python - "$W" <<'PY'
import json, sys, librosa, soundfile as sf
from pathlib import Path
w = Path(sys.argv[1]); rows = [json.loads(l) for l in open("/mnt/eval/owner/manifest.jsonl", encoding="utf-8")]
out = []
for r in rows:
    src = "/mnt/eval/owner/" + r["audio"].split("owner-voice-v1/", 1)[1]
    dst = w / "audio24" / (Path(src).stem + ".wav")
    y, _ = librosa.load(src, sr=24000, mono=True); sf.write(dst, y, 24000)
    out.append({"audio": str(dst), "text": r["text"], "duration": r["duration"]})
ref = max((o for o in out if 4 <= o["duration"] <= 9), key=lambda o: o["duration"])["audio"]
with open(w / "owner.jsonl", "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps({"audio": o["audio"], "text": o["text"], "ref_audio": ref}, ensure_ascii=False) + "\n")
print("clips", len(out), "ref", ref)
PY
log "codec tokenization"
$V/bin/python Qwen3-TTS/finetuning/prepare_data.py --device cpu --input_jsonl $W/owner.jsonl --output_jsonl $W/owner_codes.jsonl >> $W/prepare.log 2>&1 || { log "FAILED prepare: $(tail -1 $W/prepare.log)"; exit 1; }
log "prepared $(wc -l < $W/owner_codes.jsonl) rows"
# CPU patch of the official script (kept as a copy).
sed -e 's/torch\.bfloat16/torch.float32/g' -e 's/"flash_attention_2"/"sdpa"/g' -e 's/mixed_precision="bf16"/mixed_precision="no"/' \
    Qwen3-TTS/finetuning/sft_12hz.py > $W/sft_cpu.py
cp Qwen3-TTS/finetuning/dataset.py $W/
log "training start from $INIT_MODEL"
cd $W && OMP_NUM_THREADS=30 nohup $V/bin/python sft_cpu.py --init_model_path "$INIT_MODEL" --output_model_path $W/out --train_jsonl $W/owner_codes.jsonl \
    --batch_size 2 --lr 2e-5 --num_epochs 8 --speaker_name "$SPEAKER" > $W/train.log 2>&1
log "training exit $? $(grep -E 'Loss' $W/train.log | tail -1)"
azcopy sync $W/out "$B/models/qwen3-tts-owner" --recursive --log-level ERROR >/dev/null 2>&1; log "uploaded"
