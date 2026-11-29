"""Builds cloud/avaz_next_colab.ipynb: two runs on one A100 session (one Drive consent), then the runtime frees itself.

1. Avaz-6b: avaz-5 + sentence-complete Söhbətgah clips (Avaz-6 learned early stops from clips cut mid-sentence).
2. Avaz-7b: the upstream v3 base on chatterbox-v4 (225 h, 4,482 speakers) + the same Söhbətgah subset + owner/question
   bundle. Avaz-7 (v3 on only 51 h) already cloned other voices best (female2 WER 0.207 vs avaz-5 0.393) and matched
   avaz-5 on the owner's voice; this gives it the full corpus.
Training reads only the precomputed features (speech/prompt/text tokens + speaker embedding), so the 27 GB chatterbox-v4
audio tar is not needed: its features (629 MB) and manifest are merged with the Avaz-6 ones by hard links.
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Avaz-6b + Avaz-7b (A100, one session)\n"
   "*Run all*: Avaz-6b (~30 min) → Avaz-7b (~2.5 h) → the last cell frees the runtime. Checkpoints go to Drive "
   "`tts/runs/az-t3-v6b` and `tts/runs/az-t3-v7b`; a disconnect resumes from them on *Run all*.")
code('BATCH, GRAD_ACCUM = 16, 2\n'
     'OS6 = "--oversample-source owner-replay-v1=3 --oversample-source question-human-v2=6"\n'
     'OS7 = OS6 + " --oversample-source owner-voice-v1=3"')
code('from google.colab import drive\n'
     'drive.mount("/content/drive", timeout_ms=900000)   # 15 min to approve the Google sign-in popup\n'
     'import os, sys, json, pathlib, subprocess\n'
     'BASE = pathlib.Path("/content/drive/MyDrive/AzCall-backup/tts")\n'
     'gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout\n'
     'print(gpu)\n'
     'if int(gpu.split(",")[1]) < 30000:\n'
     '    BATCH, GRAD_ACCUM = 8, 4')
code('%%bash\n'
     'pip -q install --no-deps "chatterbox-tts==0.1.7" 2>&1 | tail -1\n'
     'pip -q install "s3tokenizer==0.3.0" "conformer==0.3.2" "diffusers>=0.29" resemble-perth pyloudnorm omegaconf "pykakasi==2.3.0" \\\n'
     '  einops onnx "transformers>=4.46,<5" accelerate safetensors soundfile librosa num2words 2>&1 | tail -1')
code('# features only: Avaz-6 clips (sentence-complete manifest) and chatterbox-v4\n'
     'D6, D4, D7 = "/content/data/avaz6b", "/content/data/v4", "/content/data/avaz7b"\n'
     'for d, tar in ((D6, "avaz6-v1-f1-az.tar"), (D4, "chatterbox-v4-az.tar")):\n'
     '    if not os.path.isdir(f"{d}/preprocess"):\n'
     '        os.makedirs(d, exist_ok=True)\n'
     '        subprocess.run(["tar", "-xf", str(BASE / "features" / tar), "-C", d], check=True)\n'
     '!cp "{BASE}/data/avaz6-v2c.manifest.jsonl" "{D6}/manifest.jsonl"\n'
     '!cp "{BASE}/data/chatterbox-v4.manifest.jsonl" "{D4}/manifest.jsonl"\n'
     'os.makedirs(f"{D7}/preprocess", exist_ok=True)\n'
     'rows, seen = [], set()\n'
     'for d in (D4, D6):\n'
     '    for line in open(f"{d}/manifest.jsonl", encoding="utf-8"):\n'
     '        r = json.loads(line)\n'
     '        src = f"{d}/preprocess/{r[\'id\']}.pt"\n'
     '        if r["id"] in seen or not os.path.exists(src):\n'
     '            continue\n'
     '        seen.add(r["id"]); rows.append(r)\n'
     '        dst = f"{D7}/preprocess/{r[\'id\']}.pt"\n'
     '        if not os.path.exists(dst):\n'
     '            os.link(src, dst)\n'
     'with open(f"{D7}/manifest.jsonl", "w", encoding="utf-8") as f:\n'
     '    f.writelines(json.dumps(r, ensure_ascii=False) + "\\n" for r in rows)\n'
     'from collections import Counter\n'
     'print(len(rows), "rows,", round(sum(r["duration"] for r in rows) / 3600, 1), "h,", Counter(r.get("source") for r in rows))\n'
     '!mkdir -p /content/code && cp -r "{BASE}/code-v6/." /content/code/\n'
     'MODEL_DIR = str(BASE / "base-model")')
code('# 1. Avaz-6b: avaz-5 + sentence-complete Söhbətgah (Avaz-6 peaked at step 750 of 2500)\n'
     '!cd /content && python /content/code/train_t3.py --data {D6} --out "{BASE}/runs/az-t3-v6b" --model-dir {MODEL_DIR} \\\n'
     '    --language-token az --init-t3 "{BASE}/runs/az-t3-v5s/checkpoint-1250" --lr 3e-6 --max-steps 1200 --eval-steps 150 \\\n'
     '    --warmup-steps 100 --batch-size {BATCH} --grad-accum {GRAD_ACCUM} --precision bf16 --workers 4 {OS6}\n'
     '!cat "{BASE}/runs/az-t3-v6b/best/export.json" | head -4')
code('# 2. Avaz-7b: upstream v3 on 247 h (long warm-up as in az-t3-v3; Avaz-7 on 51 h peaked at step 1250 of 3000)\n'
     'from huggingface_hub import hf_hub_download\n'
     'V3 = hf_hub_download("ResembleAI/chatterbox", "t3_mtl23ls_v3.safetensors", local_dir="/content/v3")\n'
     '!cd /content && python /content/code/train_t3.py --data {D7} --out "{BASE}/runs/az-t3-v7b" --model-dir {MODEL_DIR} \\\n'
     '    --language-token az --init-t3 {V3} --reset-language-token --lr 1e-5 --max-steps 6000 --eval-steps 500 \\\n'
     '    --warmup-steps 1000 --batch-size {BATCH} --grad-accum {GRAD_ACCUM} --precision bf16 --workers 4 {OS7}\n'
     '!cat "{BASE}/runs/az-t3-v7b/best/export.json" | head -4')
code('# done: give the A100 back (an unattended session would otherwise keep spending compute units)\n'
     'from google.colab import runtime\n'
     'runtime.unassign()')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_suffix(".ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
