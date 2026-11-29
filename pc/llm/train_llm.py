"""QLoRA SFT of a small open model on the Claude-written Azerbaijani call dialogues (llm/data/dialogues.jsonl).

Each dialogue yields up to --per-dialogue samples: prompt = system + conversation so far, completion = the next
operator turn (loss only on the completion). Then: merge the adapter, convert to GGUF and quantize to Q4_K_M for
llama.cpp (the live agent's AZCALL_LLM_BASE_URL path).

Usage: python train_llm.py prep                       -> data/sft_train.jsonl, data/sft_val.jsonl
       python train_llm.py train --base Qwen/Qwen3.5-4B --out runs/qwen4b-r1
       python train_llm.py merge --base ... --out runs/qwen4b-r1   (writes runs/.../merged + gguf)
"""
import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"

DOMAIN_LINE = {
    "retail": "Şirkət: elektronika və məişət texnikası mağazası.", "bank": "Şirkət: bank.",
    "telecom": "Şirkət: mobil operator.", "clinic": "Şirkət: özəl klinika.", "courier": "Şirkət: kuryer xidməti.",
    "utility": "Şirkət: kommunal xidmətlər.", "travel": "Şirkət: aviabilet və turizm agentliyi.",
    "restaurant": "Şirkət: restoran və yemək çatdırılması.", "general": "Sən ümumi səsli köməkçisən.",
}
sys.path.insert(0, str(HERE))
from eval_llm import SYSTEM  # noqa: E402  (same instructions at train and serve time)

_persona_file = ROOT / "project/platform/tools/demo/persona.kontakt-open.az.txt"
LIVE_PERSONA = (re.sub(r"\{facts\.az\.txt[^}]*\}", "(Faktlar faylı yoxdur: dəqiq rəqəm vermə, dəqiqləşdirici sual ver.)",
                       _persona_file.read_text(encoding="utf-8")) if _persona_file.exists() else SYSTEM)


def prep(per_dialogue: int, val_frac: float) -> None:
    rows = [json.loads(x) for name in ("dialogues.jsonl", "dialogues_sync.jsonl") if (DATA / name).exists()
            for x in (DATA / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    rnd = random.Random(0)
    rnd.shuffle(rows)
    n_val = int(len(rows) * val_frac)
    for split, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        out = (DATA / f"sft_{split}.jsonl").open("w", encoding="utf-8")
        n = 0
        for d in part:
            turns = [t for t in d["turns"] if t["text"].strip()]
            sysmsg = SYSTEM + "\n" + DOMAIN_LINE.get(d["domain"], "")
            if d["domain"] in ("retail", "general") and rnd.random() < 0.5:
                sysmsg = LIVE_PERSONA  # the live agent's real system prompt, so serving matches training
            idx =[i for i, t in enumerate(turns) if t["role"] == "assistant" and i > 0]
            for i in rnd.sample(idx, min(per_dialogue, len(idx))):
                hist = [{"role": t["role"], "content": t["text"]} for t in turns[:i]]
                if hist[-1]["role"] != "user":
                    continue
                out.write(json.dumps({"prompt": [{"role": "system", "content": sysmsg}] + hist,
                                      "completion": [{"role": "assistant", "content": turns[i]["text"]}],
                                      # served with thinking off (llama.cpp enable_thinking=false): same template here
                                      "chat_template_kwargs": {"enable_thinking": False}},
                                     ensure_ascii=False) + "\n")
                n += 1
        out.close()
        print(split, "dialogues", len(part), "samples", n)


def train(base: str, out: str, epochs: float, lr: float, rank: int, max_len: int, bs: int, accum: int,
          max_steps: int = -1) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    ds = load_dataset("json", data_files={"train": str(DATA / "sft_train.jsonl"), "val": str(DATA / "sft_val.jsonl")})
    cfg = SFTConfig(output_dir=str(HERE / out), num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr, lr_scheduler_type="cosine",
                    warmup_steps=0.03,  # transformers 5: a float < 1 is the warmup ratio per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
                    per_device_eval_batch_size=bs, eval_strategy="steps", eval_steps=200, save_steps=200,
                    save_total_limit=2, logging_steps=20, bf16=True, max_length=max_len, gradient_checkpointing=True,
                    report_to=[], completion_only_loss=True, load_best_model_at_end=True,
                    metric_for_best_model="eval_loss", dataloader_num_workers=0)
    # multimodal bases (Gemma 4 E4B: vision + audio towers) get LoRA only on the language model's projections
    multimodal = any(".language_model." in n for n, _ in model.named_modules())
    target = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$" if multimodal
              else "all-linear")
    peft_cfg = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.05, target_modules=target, task_type="CAUSAL_LM")
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["val"], processing_class=tok,
                    peft_config=peft_cfg)
    tr.train()
    tr.save_model(str(HERE / out / "adapter"))
    print(json.dumps({"eval": tr.evaluate()}))


def merge(base: str, out: str, quant: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = HERE / out
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, str(run / "adapter")).merge_and_unload()
    model.save_pretrained(str(run / "merged"), safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(str(run / "merged"))
    src = next((ROOT / "bin/llama-src").glob("llama.cpp-*"))  # same tag as bin/llama (b11874)
    f16 = run / "model-f16.gguf"
    env = {**__import__("os").environ, "PYTHONPATH": str(src / "gguf-py")}
    subprocess.run([sys.executable, str(src / "convert_hf_to_gguf.py"), str(run / "merged"), "--outfile", str(f16),
                    "--outtype", "f16"], check=True, env=env)
    subprocess.run([str(ROOT / "bin/llama/llama-quantize.exe"), str(f16), str(run / f"model-{quant}.gguf"), quant], check=True)
    f16.unlink()
    print("gguf:", run / f"model-{quant}.gguf")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "merge"])
    ap.add_argument("--base")
    ap.add_argument("--out", default="runs/r1")
    ap.add_argument("--per-dialogue", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N steps")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--quant", default="Q4_K_M")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.per_dialogue, a.val_frac)
    elif a.cmd == "train":
        train(a.base, a.out, a.epochs, a.lr, a.rank, a.max_len, a.bs, a.accum, a.max_steps)
    else:
        merge(a.base, a.out, a.quant)
