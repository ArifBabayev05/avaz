"""Builds cloud/avaz6_train_colab.ipynb: Avaz-6 = SFT continuation of the product voice (avaz-5-s1250) on Söhbətgah r4
(59 h, 250 speakers, quality-filtered + ECAPA speaker clusters) + the question/owner bundle, with the BOS-fixed
train_t3.py (bos-v1). Everything lives on Drive (MyDrive/AzCall-backup/tts), so a recycled runtime resumes."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Avaz-6 — T3 SFT on Söhbətgah r4 (A100/L4)\n"
   "Starts from the product voice `az-t3-v5s/s1250`; code `tts/code-v6` (BOS-fixed `train_t3.py`); data `tts/data/avaz6-v1.tar`.\n"
   "Checkpoints go to `tts/runs/az-t3-v6` every `EVAL_STEPS`; *Runtime → Run all* resumes after a disconnect.")
code('DATASET, RUN, INIT_T3 = "avaz6-v1", "az-t3-v6", "az-t3-v5s/checkpoint-1250"   # = avaz-5-s1250 (eval_loss 5.5867)\n'
     'LR, MAX_STEPS, EVAL_STEPS, WARMUP = 3e-6, 2500, 250, 100\n'
     'BATCH, GRAD_ACCUM = 16, 2   # effective 32 (roadmap); on L4 24 GB use 8, 4\n'
     'OVERSAMPLE_SOURCE = ["owner-replay-v1=3", "question-human-v2=6"]   # owner voice identity + question prosody')
code('from google.colab import drive\n'
     'drive.mount("/content/drive", timeout_ms=900000)   # 15 min to approve the Google sign-in popup\n'
     'import os, sys, pathlib, subprocess\n'
     'BASE = pathlib.Path("/content/drive/MyDrive/AzCall-backup/tts")\n'
     '!nvidia-smi --query-gpu=name,memory.total --format=csv\n'
     'gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout\n'
     'if int(gpu.split()[0]) < 30000:\n'
     '    BATCH, GRAD_ACCUM = 8, 4\n'
     'print("batch", BATCH, "x", GRAD_ACCUM)')
code('%%bash\n'
     'pip -q install --no-deps "chatterbox-tts==0.1.7" 2>&1 | tail -1\n'
     'pip -q install "s3tokenizer==0.3.0" "conformer==0.3.2" "diffusers>=0.29" resemble-perth pyloudnorm omegaconf "pykakasi==2.3.0" \\\n'
     '  einops onnx "transformers>=4.46,<5" accelerate safetensors soundfile librosa num2words 2>&1 | tail -1\n'
     'python -c "import chatterbox, torch; print(\'ok\', torch.__version__, torch.cuda.get_device_name(0))"')
code('DATA = f"/content/data/{DATASET}"\n'
     'if not os.path.isdir(DATA):\n'
     '    os.makedirs("/content/data", exist_ok=True)\n'
     '    !tar -xf "{BASE}/data/{DATASET}.tar" -C /content/data\n'
     '# Turkish-mixed episodes removed (train/filter_v6_manifest.py): the filtered manifest replaces the one in the tar\n'
     '!cp "{BASE}/data/{DATASET}.manifest.jsonl" "{DATA}/manifest.jsonl"\n'
     '!mkdir -p /content/code && cp -r "{BASE}/code-v6/." /content/code/\n'
     'sys.path.insert(0, "/content/code")\n'
     'MODEL_DIR = str(BASE / "base-model")\n'
     'from cb_models import resolve_model_dir\n'
     'print(resolve_model_dir(MODEL_DIR)); print(sum(1 for _ in open(DATA + "/manifest.jsonl")), "manifest rows")')
code('# speech tokens + speaker embeddings (resumable); cached on Drive as a tar for later sessions\n'
     'FEAT = BASE / "features" / f"{DATASET}-f1-az.tar"   # f1 = filtered manifest\n'
     'if FEAT.exists() and not os.path.isdir(f"{DATA}/preprocess"):\n'
     '    !tar -xf "{FEAT}" -C {DATA}\n'
     '!python /content/code/precompute_tokens.py --data {DATA} --model-dir {MODEL_DIR} --language-token az --device cuda --batch 16\n'
     'if not FEAT.exists():\n'
     '    !tar -cf /content/feat.tar -C {DATA} preprocess && cp /content/feat.tar "{FEAT}"\n'
     'print(len(os.listdir(f"{DATA}/preprocess")), "features")')
code('OS = " ".join(f"--oversample-source {o}" for o in OVERSAMPLE_SOURCE)\n'
     '!cd /content && python /content/code/train_t3.py --data {DATA} --out "{BASE}/runs/{RUN}" --model-dir {MODEL_DIR} \\\n'
     '    --language-token az --init-t3 "{BASE}/runs/{INIT_T3}" --lr {LR} --max-steps {MAX_STEPS} --eval-steps {EVAL_STEPS} \\\n'
     '    --warmup-steps {WARMUP} --batch-size {BATCH} --grad-accum {GRAD_ACCUM} --precision bf16 --workers 4 {OS}')
code('!ls -la "{BASE}/runs/{RUN}" "{BASE}/runs/{RUN}/best"; !cat "{BASE}/runs/{RUN}/best/export.json" | head -20')
md("## Avaz-7 — the same data on the upstream v3 base\n"
   "ResembleAI's `t3_mtl23ls_v3` (same T3 config as v2: \"more natural, conversational speech, reduced hallucination\"). "
   "`[az]` starts from `[tr]` (`--reset-language-token`); higher LR than the continuation run because the language is new. "
   "Features are shared with Avaz-6 (they depend only on the S3 tokenizer and the voice encoder).")
code('from huggingface_hub import hf_hub_download\n'
     'V3 = hf_hub_download("ResembleAI/chatterbox", "t3_mtl23ls_v3.safetensors", local_dir="/content/v3")\n'
     'RUN7, LR7, STEPS7 = "az-t3-v7v3", 1e-5, 3000\n'
     '!cd /content && python /content/code/train_t3.py --data {DATA} --out "{BASE}/runs/{RUN7}" --model-dir {MODEL_DIR} \\\n'
     '    --language-token az --init-t3 {V3} --reset-language-token --lr {LR7} --max-steps {STEPS7} --eval-steps {EVAL_STEPS} \\\n'
     '    --warmup-steps 200 --batch-size {BATCH} --grad-accum {GRAD_ACCUM} --precision bf16 --workers 4 {OS}\n'
     '!ls -la "{BASE}/runs/{RUN7}/best"; !cat "{BASE}/runs/{RUN7}/best/export.json" | head -12')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_suffix(".ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
