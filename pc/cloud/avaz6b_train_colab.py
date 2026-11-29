"""Builds cloud/avaz6b_train_colab.ipynb: Avaz-6b = Avaz-6 with sentence-complete Söhbətgah clips only.

Avaz-6 (avaz-5 + 51 h Söhbətgah) gained question intonation (+1.29 st, 4/5 seeds) and DNSMOS but lost words: it ends
utterances early ("Bəli." and stop, last word cut), learned from podcast clips cut mid-sentence (35 % end with a comma
or no punctuation). 6b keeps clips that start with a capital and end with . ? ! (20.8 h, 221 speakers) + the
owner/question bundle. Features are the Avaz-6 ones (same clips, same tokenizer), so no precompute. The last cell
releases the runtime (runtime.unassign), so an unattended session stops spending compute units.
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Avaz-6b — sentence-complete Söhbətgah clips (A100)\n"
   "Init `az-t3-v5s/checkpoint-1250` (= avaz-5); manifest `tts/data/avaz6-v2c.manifest.jsonl`; features "
   "`tts/features/avaz6-v1-f1-az.tar`; output `tts/runs/az-t3-v6b`. *Run all*; the last cell frees the runtime.")
code('DATASET, MANIFEST, RUN, INIT_T3 = "avaz6-v1", "avaz6-v2c", "az-t3-v6b", "az-t3-v5s/checkpoint-1250"\n'
     'LR, MAX_STEPS, EVAL_STEPS, WARMUP = 3e-6, 1200, 150, 100   # Avaz-6 peaked at step 750 of 2500\n'
     'BATCH, GRAD_ACCUM = 16, 2\n'
     'OVERSAMPLE_SOURCE = ["owner-replay-v1=3", "question-human-v2=6"]')
code('from google.colab import drive\n'
     'drive.mount("/content/drive", timeout_ms=900000)   # 15 min to approve the Google sign-in popup\n'
     'import os, sys, pathlib, subprocess\n'
     'BASE = pathlib.Path("/content/drive/MyDrive/AzCall-backup/tts")\n'
     'gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout\n'
     'print(gpu)\n'
     'if int(gpu.split(",")[1]) < 30000:\n'
     '    BATCH, GRAD_ACCUM = 8, 4')
code('%%bash\n'
     'pip -q install --no-deps "chatterbox-tts==0.1.7" 2>&1 | tail -1\n'
     'pip -q install "s3tokenizer==0.3.0" "conformer==0.3.2" "diffusers>=0.29" resemble-perth pyloudnorm omegaconf "pykakasi==2.3.0" \\\n'
     '  einops onnx "transformers>=4.46,<5" accelerate safetensors soundfile librosa num2words 2>&1 | tail -1')
code('DATA = f"/content/data/{DATASET}"\n'
     'if not os.path.isdir(DATA):\n'
     '    os.makedirs("/content/data", exist_ok=True)\n'
     '    !tar -xf "{BASE}/data/{DATASET}.tar" -C /content/data\n'
     'if not os.path.isdir(f"{DATA}/preprocess"):\n'
     '    !tar -xf "{BASE}/features/{DATASET}-f1-az.tar" -C {DATA}\n'
     '!cp "{BASE}/data/{MANIFEST}.manifest.jsonl" "{DATA}/manifest.jsonl"\n'
     '!mkdir -p /content/code && cp -r "{BASE}/code-v6/." /content/code/\n'
     'MODEL_DIR = str(BASE / "base-model")\n'
     'print(sum(1 for _ in open(DATA + "/manifest.jsonl")), "manifest rows;", len(os.listdir(DATA + "/preprocess")), "features")')
code('OS = " ".join(f"--oversample-source {o}" for o in OVERSAMPLE_SOURCE)\n'
     '!cd /content && python /content/code/train_t3.py --data {DATA} --out "{BASE}/runs/{RUN}" --model-dir {MODEL_DIR} \\\n'
     '    --language-token az --init-t3 "{BASE}/runs/{INIT_T3}" --lr {LR} --max-steps {MAX_STEPS} --eval-steps {EVAL_STEPS} \\\n'
     '    --warmup-steps {WARMUP} --batch-size {BATCH} --grad-accum {GRAD_ACCUM} --precision bf16 --workers 4 {OS}\n'
     '!cat "{BASE}/runs/{RUN}/best/export.json" | head -4')
code('# done: give the A100 back (an unattended session would otherwise keep spending compute units)\n'
     'from google.colab import runtime\n'
     'runtime.unassign()')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_suffix(".ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
