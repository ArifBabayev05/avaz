"""Fine-tune Chatterbox Multilingual's T3 (text -> speech tokens) on precomputed features; S3Gen and the voice encoder stay frozen.

Follows the Uzbek precedent (Tohirju/chatterbox-mtl-uzbek: t3_mtl23ls_v2, [tr] token, lr 1e-5) and the recipe of
gokhaneraslan/chatterbox-finetuning (same .pt features; since v3: the prompt is another clip of the speaker, all
speech tokens are supervised, text-embedding dropout trains the CFG branch; HF Trainer with gradient checkpointing). Added for Colab: the multilingual engine, a validation
split with best-checkpoint export, periodic checkpoints to Drive and automatic resume from the last one (weights only: 6 GB optimizer
states never finished uploading through the Drive FUSE and a lost runtime left only empty checkpoint dirs).
--out holds checkpoint-N/ (resumable, optimizer included), best/ and final/ with t3_mtl23ls_v2.safetensors + tokenizer
json: drop them next to the base ve.pt / s3gen.pt / conds.pt and ChatterboxMultilingualTTS.from_local() loads them.
Usage: train_t3.py --data /content/data/chatterbox-v1 --out /content/drive/MyDrive/AzCall-backup/tts/runs/az-t3-v1 \
         [--model-dir DIR] [--language-token tr|az] [--lr 1e-5] [--batch-size 16 --grad-accum 2] [--max-steps 10000] \
         [--eval-steps 500] [--precision bf16|fp16|fp32] [--oversample arif=3] [--init-t3 runs/az-t3-v1/best]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import math
import random
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cb_models import T3_FILE, TOKENIZER_FILE, load_t3_state, resolve_model_dir, token_ids, tokenizer_json  # noqa: E402
from feature_contract import partition_rows  # noqa: E402

IGNORE = -100


class FeatureDataset(Dataset):
    """One training example = (text, speech tokens) of a clip + a speech PROMPT taken from ANOTHER clip of the same
    speaker (the way inference conditions on a separate reference clip). The first recipe used the clip's own first
    3 s as prompt and masked that region out of the loss: the model learnt "prompt = start of this utterance", ignored
    real reference clips, never saw utterance onsets and got no gradient from clips shorter than the prompt."""

    def __init__(self, feature_dir: Path, ids: list[str], hp, max_text_len: int, max_speech_len: int, cond_dropout: float,
                 text_dropout: float = 0.0, speaker_of: dict | None = None, prompt_len: int = 150, same_clip_prompt: bool = False,
                 deterministic: bool = False, prefer_separate_prompts: bool = False):
        self.dir, self.ids, self.hp = feature_dir, ids, hp
        self.max_text_len, self.max_speech_len, self.cond_dropout = max_text_len, max_speech_len, cond_dropout
        self.text_dropout, self.prompt_len, self.same_clip_prompt = text_dropout, prompt_len, same_clip_prompt
        self.deterministic = deterministic
        self.prefer_separate_prompts = prefer_separate_prompts
        self.speaker_of = speaker_of or {}
        self.by_speaker: dict[str, list[str]] = {}
        for clip_id in sorted(set(ids)):
            self.by_speaker.setdefault(self.speaker_of.get(clip_id, clip_id), []).append(clip_id)
        self.long_by_speaker = {}
        if prefer_separate_prompts:
            for speaker, clips in self.by_speaker.items():
                eligible=[]
                for clip_id in clips:
                    tokens=torch.load(self.dir/f"{clip_id}.pt",weights_only=True)["speech_tokens"].long()
                    if len(self._without_stop(tokens))>=prompt_len: eligible.append(clip_id)
                self.long_by_speaker[speaker]=eligible

    def _without_stop(self, tokens):
        stop=getattr(self.hp,"stop_speech_token",None)
        return tokens[:-1] if len(tokens) and stop is not None and int(tokens[-1])==stop else tokens

    def __len__(self) -> int:
        return len(self.ids)

    def _prompt(self, clip_id: str, d: dict) -> torch.Tensor:
        n = self.prompt_len
        rng = random.Random(int.from_bytes(hashlib.sha256(clip_id.encode()).digest()[:8], "big")) \
            if self.deterministic else random
        if not self.same_clip_prompt:
            if self.prefer_separate_prompts:
                eligible=[other for other in self.long_by_speaker.get(self.speaker_of.get(clip_id,clip_id),[]) if other!=clip_id]
                if eligible:
                    other=rng.choice(eligible)
                    tokens=self._without_stop(torch.load(self.dir/f"{other}.pt",weights_only=True)["speech_tokens"].long())
                    start=rng.randint(0,len(tokens)-n)
                    return tokens[start:start+n]
            others = [o for o in self.by_speaker.get(self.speaker_of.get(clip_id, clip_id), []) if o != clip_id]
            for other in rng.sample(others, min(3, len(others))):  # a few tries to find a long enough clip
                tokens = torch.load(self.dir / f"{other}.pt", weights_only=True)["speech_tokens"].long()
                if len(tokens) >= n:
                    start = rng.randint(0, len(tokens) - n)  # any 6 s window of the other clip
                    return tokens[start:start + n]
            own = d["speech_tokens"].long()
            if len(own) >= 2 * n:  # single-clip speaker: the clip's tail, which the start never overlaps
                return own[-n:]
        tokens = d["prompt_tokens"].long()  # the clip's own first 3 s (old behaviour / short-clip fallback)
        return tokens.repeat((n + len(tokens) - 1) // len(tokens))[:n] if len(tokens) < n else tokens[:n]

    def __getitem__(self, index: int) -> dict:
        clip_id = self.ids[index]
        d = torch.load(self.dir / f"{clip_id}.pt", weights_only=True)
        text = d["text_tokens"].long()[: self.max_text_len - 2]
        text = torch.cat([torch.tensor([self.hp.start_text_token]), text, torch.tensor([self.hp.stop_text_token])])
        speech = d["speech_tokens"].long()[: self.max_speech_len]
        speaker_emb, prompt = d["speaker_emb"].float(), self._prompt(clip_id, d)
        if self.cond_dropout and random.random() < self.cond_dropout:  # a few fully unconditional samples
            speaker_emb, prompt = torch.zeros_like(speaker_emb), torch.zeros_like(prompt)
        # Chatterbox's inference CFG zeroes the TEXT embedding of the unconditional branch, so that is the branch to train.
        text_keep = 0.0 if self.text_dropout and random.random() < self.text_dropout else 1.0
        return {"text_tokens": text, "speech_tokens": speech, "speaker_emb": speaker_emb, "prompt_tokens": prompt,
                "text_keep": torch.tensor(text_keep)}


def collate(batch: list[dict]) -> dict:
    return {
        "text_tokens": pad_sequence([b["text_tokens"] for b in batch], batch_first=True, padding_value=0),
        "text_token_lens": torch.tensor([len(b["text_tokens"]) for b in batch]),
        "speech_tokens": pad_sequence([b["speech_tokens"] for b in batch], batch_first=True, padding_value=0),
        "speech_token_lens": torch.tensor([len(b["speech_tokens"]) for b in batch]),
        "speaker_emb": torch.stack([b["speaker_emb"] for b in batch]),
        "prompt_tokens": pad_sequence([b["prompt_tokens"] for b in batch], batch_first=True, padding_value=0),
        "text_keep": torch.stack([b["text_keep"] for b in batch]),
    }


class T3Trainee(nn.Module):
    """Wraps T3 so HF Trainer gets a loss: next-token CE over text and all speech tokens (the prompt is another clip,
    so nothing is copied). A forward hook zeroes the text embeddings of the samples chosen for text dropout."""

    def __init__(self, t3):
        super().__init__()
        self.t3 = t3
        self._text_keep = None
        self.t3.text_emb.register_forward_hook(
            lambda module, inputs, output: output if self._text_keep is None else output * self._text_keep.to(output.dtype)[:, None, None])

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **_):  # transformers 5 adds kwargs
        self.t3.tfmr.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def forward(self, text_tokens, text_token_lens, speech_tokens, speech_token_lens, speaker_emb, prompt_tokens, text_keep=None):
        from chatterbox.models.t3.modules.cond_enc import T3Cond  # noqa: PLC0415

        batch = text_tokens.size(0)
        self._text_keep = text_keep if (self.training and text_keep is not None) else None
        cond = T3Cond(speaker_emb=speaker_emb, cond_prompt_speech_tokens=prompt_tokens,
                      emotion_adv=0.5 * torch.ones(batch, 1, 1, device=text_tokens.device))
        out = self.t3.forward(t3_cond=cond, text_tokens=text_tokens, text_token_lens=text_token_lens,
                              speech_tokens=speech_tokens, speech_token_lens=speech_token_lens, training=True)
        self._text_keep = None
        speech_labels = speech_tokens[:, 1:]
        pos = torch.arange(speech_labels.size(1), device=speech_labels.device)[None]
        speech_mask = pos >= speech_token_lens[:, None] - 1  # every real speech token is supervised, onsets included
        loss_speech = F.cross_entropy(out.speech_logits[:, :-1].transpose(1, 2), speech_labels.masked_fill(speech_mask, IGNORE), ignore_index=IGNORE)
        text_labels = text_tokens[:, 1:]
        pos = torch.arange(text_labels.size(1), device=text_labels.device)[None]
        text_mask = pos >= text_token_lens[:, None] - 1
        loss_text = F.cross_entropy(out.text_logits[:, :-1].transpose(1, 2), text_labels.masked_fill(text_mask, IGNORE), ignore_index=IGNORE)
        return {"loss": loss_text + loss_speech, "loss_text": loss_text.detach(), "loss_speech": loss_speech.detach()}


def export(t3, tokenizer_path: Path, target: Path, info: dict) -> None:
    from safetensors.torch import save_file  # noqa: PLC0415

    target.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in t3.state_dict().items()}, str(target / T3_FILE))
    shutil.copy(tokenizer_path, target / TOKENIZER_FILE)
    (target / "export.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="prepare_data.py dir with manifest.jsonl and preprocess/*.pt")
    parser.add_argument("--out", required=True, help="run dir (on Drive): checkpoints, best/, final/, logs/")
    parser.add_argument("--model-dir", help="base model files (default: HF cache)")
    parser.add_argument("--init-t3", help="start from this T3 instead of the base (Stage B voice adaptation, or a best/ dir)")
    parser.add_argument("--feature-dir", help="precomputed features for a versioned recipe (default: DATA/preprocess)")
    parser.add_argument("--language-token", default="tr")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--epochs", type=float, default=0, help="train by epochs instead of --max-steps")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=500, help="also the checkpoint interval")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16", help="fp16 = mixed precision with loss scaling for GPUs without bf16 (Kaggle T4)")
    parser.add_argument("--cond-dropout", type=float, default=0.05, help="fully unconditional samples (speaker+prompt zeroed)")
    parser.add_argument("--text-dropout", type=float, default=0.1, help="samples whose text embedding is zeroed: the branch inference CFG uses")
    parser.add_argument("--prompt-len", type=int, default=150, help="speech-prompt tokens taken from another clip of the speaker (150 = 6 s, as at inference)")
    parser.add_argument("--same-clip-prompt", action="store_true", help="old recipe: the clip's own first 3 s as prompt")
    parser.add_argument("--prefer-separate-prompts", action="store_true",
                        help="index all adequate other-clip prompts instead of falling back after only three random tries")
    parser.add_argument("--max-text-len", type=int, default=2048, help="T3Config.multilingual().max_text_tokens")
    parser.add_argument("--max-speech-len", type=int, default=850)
    parser.add_argument("--oversample", action="append", default=[], help="speaker=k: repeat that speaker's clips k times")
    parser.add_argument("--oversample-source", action="append", default=[], help="source=k: repeat only training examples from a source")
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--random-init", action="store_true", help="smoke test without base weights")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from chatterbox.models.t3 import T3  # noqa: PLC0415
    from chatterbox.models.t3.modules.t3_config import T3Config  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415
    from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: PLC0415
    from transformers.trainer_utils import get_last_checkpoint  # noqa: PLC0415

    # Guard: a notebook cell re-run (or a stuck kernel's queued "Run all") must not start a second training on the
    # same GPU next to one launched from the terminal.
    import subprocess  # noqa: PLC0415

    # ancestors (the `sh -c "cd ... && python train_t3.py"` that launched us) carry "train_t3.py" in their command line too
    ancestors, pid = {str(os.getpid())}, os.getppid()
    while pid > 1:
        ancestors.add(str(pid))
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        pid = int(out) if out.isdigit() else 1
    others = [l for l in subprocess.run(["pgrep", "-af", "train_t3.py"], capture_output=True, text=True).stdout.splitlines()
              if l.split()[0] not in ancestors and "python" in l]
    if others and not os.environ.get("AZCALL_ALLOW_PARALLEL_TRAIN"):
        print(json.dumps({"abort": "another train_t3 process is running on this machine", "pids": [l.split()[0] for l in others]}))
        return
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = resolve_model_dir(args.model_dir)
    tok_path = tokenizer_json(base, args.language_token, data / "tokenizer")
    hp = T3Config.multilingual()
    hp.use_cache = False
    t3 = T3(hp)
    if not args.random_init:
        t3.load_state_dict(load_t3_state(Path(args.init_t3)) if args.init_t3 else load_file(str(base / T3_FILE)), strict=True)
    if f"[{args.language_token}]" not in json.loads((base / TOKENIZER_FILE).read_text(encoding="utf-8"))["model"]["vocab"]:
        new_id, tr_id = token_ids(tok_path, f"[{args.language_token}]", "[tr]")
        # A checkpoint given with --init-t3 may already carry a TRAINED language token: keep it. (Before this check
        # every continuation run silently reset [az] to the Turkish copy and had to relearn it - v2 and v2b both
        # started at eval 5.85 although their init checkpoints were at 5.81 / 5.69.)
        trained = args.init_t3 and not torch.equal(t3.text_emb.weight[new_id], t3.text_emb.weight[tr_id])
        if trained:
            print(json.dumps({"new_token": f"[{args.language_token}]", "id": new_id, "init_from": "init-t3 (trained, kept)"}))
        else:
            with torch.no_grad():  # new language token starts as a copy of Turkish, the closest language in the model
                t3.text_emb.weight[new_id] = t3.text_emb.weight[tr_id]
                t3.text_head.weight[new_id] = t3.text_head.weight[tr_id]
            print(json.dumps({"new_token": f"[{args.language_token}]", "id": new_id, "init_from": "[tr]"}))
    t3.train()

    rows = [json.loads(l) for l in (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    features = Path(args.feature_dir) if args.feature_dir else data / "preprocess"
    recipe_path = features/"feature_recipe.json"
    args.feature_recipe = json.loads(recipe_path.read_text()) if recipe_path.exists() else {"provenance": "unmarked_legacy"}
    rows = [r for r in rows if (features / f"{r['id']}.pt").exists()]
    repeat = {k: int(v) for k, v in (s.split("=") for s in args.oversample)}
    source_repeat = {k: int(v) for k, v in (s.rsplit("=", 1) for s in args.oversample_source)}
    train_ids, val_ids = partition_rows(rows, repeat, source_repeat)
    speaker_of = {r["id"]: r["speaker"] for r in rows}
    train_ds = FeatureDataset(features, train_ids, hp, args.max_text_len, args.max_speech_len, args.cond_dropout, args.text_dropout,
                              speaker_of, args.prompt_len, args.same_clip_prompt, prefer_separate_prompts=args.prefer_separate_prompts)
    val_ds = FeatureDataset(features, val_ids, hp, args.max_text_len, args.max_speech_len, 0.0, 0.0, speaker_of, args.prompt_len,
                            args.same_clip_prompt, deterministic=True, prefer_separate_prompts=args.prefer_separate_prompts)
    if args.prefer_separate_prompts:
        coverage={}
        for label,dataset in (("train",train_ds),("validation",val_ds)):
            unique=sorted(set(dataset.ids))
            available={clip:any(other!=clip for other in dataset.long_by_speaker.get(speaker_of[clip],[])) for clip in unique}
            coverage[label]={"unique_clips":len(unique),"adequate_independent_prompts":sum(available.values()),
                             "owner_clips":sum(speaker_of[clip]=="arif" for clip in unique),
                             "owner_clips_with_independent_prompts":sum(speaker_of[clip]=="arif" and available[clip] for clip in unique)}
        (out/"conditioning_coverage.json").write_text(json.dumps(coverage,indent=2))
        print(json.dumps({"conditioning_coverage":coverage}),flush=True)
    effective = args.batch_size * args.grad_accum
    print(json.dumps({"train_clips": len(train_ids), "val_clips": len(val_ids), "effective_batch": effective,
                      "steps_per_epoch": math.ceil(len(train_ids) / effective), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}))

    cuda_ok = torch.cuda.is_available()
    if cuda_ok and torch.cuda.get_device_capability(0)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
    # transformers 5 dropped logging_dir/save_safetensors (logs go to <out>/runs, safetensors is the default);
    # pass them only when the installed version still has them (Colab may pin 4.x).
    accepted = inspect.signature(TrainingArguments.__init__).parameters
    legacy = {k: v for k, v in {"logging_dir": str(out / "logs"), "save_safetensors": True}.items() if k in accepted}
    targs = TrainingArguments(
        output_dir=str(out), **legacy, per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps, weight_decay=0.0, max_grad_norm=1.0,
        max_steps=-1 if args.epochs else args.max_steps, num_train_epochs=args.epochs or 1,
        eval_strategy="steps", eval_steps=args.eval_steps, save_strategy="steps", save_steps=args.eval_steps, save_only_model=True,
        save_total_limit=args.save_total_limit, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, prediction_loss_only=True, label_names=["speech_tokens"],
        logging_steps=25, logging_first_step=True,
        report_to=["tensorboard"] if importlib.util.find_spec("tensorboard") else "none",
        bf16=args.precision == "bf16" and cuda_ok, fp16=args.precision == "fp16" and cuda_ok, gradient_checkpointing=True, remove_unused_columns=False,
        dataloader_num_workers=args.workers, dataloader_pin_memory=cuda_ok, seed=args.seed,
    )

    class ExportBest(TrainerCallback):
        best = math.inf

        def on_evaluate(self, targs_, state, control, metrics=None, model=None, **kwargs):
            loss = (metrics or {}).get("eval_loss")
            if loss is not None and loss < self.best:
                self.best = loss
                export(model.t3, tok_path, out / "best", {"step": state.global_step, "eval_loss": loss, "args": vars(args)})
                print(json.dumps({"best_export": state.global_step, "eval_loss": round(loss, 4)}), flush=True)

    trainer = Trainer(model=T3Trainee(t3), args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate, callbacks=[ExportBest()])
    last = None if args.no_resume else get_last_checkpoint(str(out))
    if last:
        print(json.dumps({"resume_from": last}))
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    trainer.train(resume_from_checkpoint=last)
    metrics = trainer.evaluate()
    export(trainer.model.t3, tok_path, out / "final", {"step": trainer.state.global_step, **metrics, "args": vars(args)})
    print(json.dumps({"final": metrics, "best_step": trainer.state.best_model_checkpoint}))


if __name__ == "__main__":
    main()
