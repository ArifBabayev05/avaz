"""Builds cloud/llm_train_colab.ipynb: QLoRA of Gemma 4 E4B (Apache-2.0) on the Claude-written Azerbaijani call
dialogues, on a Colab A100. On the home RTX 4070 SUPER (12 GB) one step took 110 s (the 262k-token vocabulary's logits
fill the card), so only the adapter is trained here; merge + GGUF + Q4_K_M run on the PC (train_llm.py merge, CPU).
Drive: AzCall-backup/llm/{code,data} in, AzCall-backup/llm/runs/gemma4e4b-r1/adapter out. Last cell frees the runtime.
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Avaz LLM — Gemma 4 E4B QLoRA (A100)\n*Run all*; the adapter goes to Drive `AzCall-backup/llm/runs/gemma4e4b-r1/adapter`, "
   "then the runtime frees itself.")
code('from google.colab import drive\n'
     'drive.mount("/content/drive", timeout_ms=900000)   # 15 min to approve the Google sign-in popup\n'
     'import os, shutil, subprocess\n'
     'D = "/content/drive/MyDrive/AzCall-backup/llm"\n'
     'print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout)')
code('%%bash\n'
     'pip -q install "transformers==5.20.2" "trl==1.16.0" peft bitsandbytes datasets accelerate anthropic 2>&1 | tail -2')
code('os.makedirs("/content/llm/data", exist_ok=True)\n'
     'for f in ("train_llm.py", "eval_llm.py"):\n'
     '    shutil.copy(f"{D}/code/{f}", "/content/llm/")\n'
     'for f in ("sft_train.jsonl", "sft_val.jsonl"):\n'
     '    shutil.copy(f"{D}/data/{f}", "/content/llm/data/")\n'
     'from huggingface_hub import snapshot_download\n'
     'BASE = snapshot_download("google/gemma-4-E4B-it", local_dir="/content/gemma")\n'
     'print(sum(1 for _ in open("/content/llm/data/sft_train.jsonl")), "train samples")')
code('RUN = "runs/gemma4e4b-r1"\n'
     '!cd /content/llm && python train_llm.py train --base {BASE} --out {RUN} --epochs 2 --bs 4 --accum 4 --max-len 1024 --lr 2e-4 --rank 16\n'
     'os.makedirs(f"{D}/{RUN}", exist_ok=True)\n'
     'shutil.copytree(f"/content/llm/{RUN}/adapter", f"{D}/{RUN}/adapter", dirs_exist_ok=True)\n'
     'print(os.listdir(f"{D}/{RUN}/adapter"))')
code('# done: give the A100 back\n'
     'from google.colab import runtime\n'
     'runtime.unassign()')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_suffix(".ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
