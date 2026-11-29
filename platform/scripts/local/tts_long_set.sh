#!/bin/zsh
# Synthesise training/tts/chatterbox/long_sentences.txt with a Chatterbox checkpoint the way the product does it:
# each passage split into sentences, every sentence synthesised separately (early-stop retry), joined with 0.3 s pauses.
# Usage: scripts/local/tts_long_set.sh az-t3-v3   -> work/tts-eval/long-<run>/arif/NN.wav
set -e
cd "$(dirname "$0")/../.."
RUN=${1:?run}; CKPT="${CKPT:-work/tts-eval/ckpt-$RUN-best}"; OUT="work/tts-eval/long-$RUN${TAG:-}"; mkdir -p "$OUT"
python3 - "$OUT" <<'PY'
import json, re, sys
out = sys.argv[1]; chunks, index = [], []
for i, p in enumerate(l.strip() for l in open("training/tts/chatterbox/long_sentences.txt", encoding="utf-8") if l.strip()):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", p) if s]
    index.append(list(range(len(chunks), len(chunks) + len(sents)))); chunks += sents
open(f"{out}/chunks.txt", "w", encoding="utf-8").write("\n".join(chunks) + "\n")
json.dump(index, open(f"{out}/index.json", "w"))
PY
work/venvs/local-ai/bin/python training/tts/chatterbox/synth_local.py --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav \
  --ckpt "$CKPT" --language-token az --sentences "$OUT/chunks.txt" --out "$OUT/chunks" --device auto --retries 4 \
  --exaggeration ${EXAG:-0.3} --cfg-weight 0.5 2>&1 | grep -E "rtf_mean" | cut -c1-120
work/venvs/local-ai/bin/python - "$OUT" <<'PY'
import json, sys, numpy as np, soundfile as sf
out = sys.argv[1]; index = json.load(open(f"{out}/index.json")); import os; os.makedirs(f"{out}/arif", exist_ok=True)
for i, ids in enumerate(index):
    parts, sr = [], 24000
    for j in ids:
        y, sr = sf.read(f"{out}/chunks/arif/{j:02d}.wav"); parts += [y, np.zeros(int(sr * 0.3))]
    sf.write(f"{out}/arif/{i:02d}.wav", np.concatenate(parts[:-1]), sr)
print("joined", len(index), "passages ->", f"{out}/arif")
PY
