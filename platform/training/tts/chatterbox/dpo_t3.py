"""DPO (direct preference optimisation, Rafailov et al. 2023) of Chatterbox Multilingual T3 on gen_candidates.py pairs.

Policy = T3 loaded like train_t3.py (trainable, weights of --init-t3); reference = the same weights frozen. For each pair the
model input is built exactly as T3.inference() builds it for sampling (chatterbox/models/t3/t3.py:259-327):
  [speaker | 32 perceiver prompt vectors | emotion_adv]  (34 positions, T3CondEnc, cond_enc.py:64-97)
  + text tokens  SOT [az] graphemes EOT  (+ text_pos_emb)
  + speech block [BOS, BOS, s1 .. sT, (EOS)] with speech_pos_emb positions [0, 0, 1 .. T, (T+1)]
(inference embeds BOS twice: once inside prepare_input_embeds(), once as bos_embed). The sequence log-prob is the sum of the
teacher-forced next-token log-probs of s1 .. sT and, when the sampler emitted it, EOS; the logits are the raw model's
(no CFG, repetition penalty, temperature or min-p: those shape the exploration distribution, not the model).
  loss = -logsigmoid(beta * ((lp_pol_w - lp_ref_w) - (lp_pol_l - lp_ref_l)))
AdamW lr 3e-7, grad clip 1.0, fp32 on cpu/mps and bf16 autocast on cuda, --batch-pairs pairs per micro-batch x --grad-accum.
Reference log-probs are computed once before the first update (the reference never changes, so this equals a frozen copy at
half the memory); --live-ref keeps a frozen deep copy instead. The result is exported with train_t3.export() into <out>/best
(t3_mtl23ls_v2.safetensors + tokenizer + export.json with the DPO settings), so synth_local.py / tts_sample_best.sh sample it
unchanged. S3Gen, the voice encoder and the tokenizer are untouched.
Usage: dpo_t3.py --pairs work/tts-eval/dpo-cands/pairs.jsonl --init-t3 work/tts-eval/ckpt-az-t3-v2-best --out runs/az-t3-v2-dpo \
         [--beta 0.05] [--lr 3e-7] [--max-steps 300] [--save-every 100] [--batch-pairs 2 --grad-accum 2] [--device auto] \
         [--bos-mode inference|single] [--no-score-eos] [--live-ref] [--sft-weight 0] [--grad-ckpt] [--train-last-layers K] [--verify-layout]
Memory: 536 M fp32 parameters + grads + Adam moments = ~8.6 GB (fine on an A100, not on a 16 GB Mac); --train-last-layers K
restricts gradients and optimizer state to the last K backbone layers + final norm + speech_head (K = 4: ~75 M trainable, ~3 GB).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cb_models import TOKENIZER_FILE, load_t3_state, pick_device, resolve_model_dir, tokenizer_json  # noqa: E402
from train_t3 import export  # noqa: E402


def load_pairs(pairs_path: Path, max_pairs: int = 0) -> list[dict]:
    """pairs.jsonl rows -> dicts with the conditioning tensors, the text tokens and both raw speech-token sequences."""
    root = pairs_path.parent
    rows = [json.loads(l) for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_pairs:
        rows = rows[:max_pairs]
    conds: dict[str, dict] = {}
    pairs = []
    for r in rows:
        if r["cond"] not in conds:
            conds[r["cond"]] = torch.load(root / r["cond"], weights_only=True)
        w = torch.load(root / r["chosen"]["tokens"], weights_only=True)
        l = torch.load(root / r["rejected"]["tokens"], weights_only=True)
        assert torch.equal(w["text_tokens"], l["text_tokens"]), (r["sid"], "chosen/rejected text tokens differ")
        pairs.append({"sid": r["sid"], "ref": r["ref"], "text": r["text"], "cond": conds[r["cond"]],
                      "text_tokens": w["text_tokens"].long(), "chosen": w["speech_tokens"].long(),
                      "rejected": l["speech_tokens"].long(), "reward_margin": r["margin"]})
    return pairs


def speech_block(tokens: torch.Tensor, hp, bos_mode: str, score_eos: bool) -> tuple[list[int], list[int], int]:
    """Speech-side ids and position indices, plus the first logit position that is scored.
    inference: [BOS, BOS, s1..] at positions [0, 0, 1..] (t3.py:259-268 + 319-327, 392-394); single: [BOS, s1..] at [0, 1..]
    (T3.forward / train_t3.py). Logits at block index k predict ids[k+1]; the first BOS -> BOS step is never scored."""
    toks = tokens.tolist()
    if toks and toks[-1] == hp.stop_speech_token and not score_eos:
        toks = toks[:-1]
    bos = hp.start_speech_token
    if bos_mode == "inference":
        return [bos, bos] + toks, [0, 0] + list(range(1, len(toks) + 1)), 1
    return [bos] + toks, list(range(len(toks) + 1)), 0


def prefix_embedding(t3, pair: dict, device: str) -> torch.Tensor:
    """Conditioning + text embeddings exactly as prepare_input_embeds() builds them (t3.py:112-119): (1, 34 + len_text, dim)."""
    from chatterbox.models.t3.modules.cond_enc import T3Cond  # noqa: PLC0415

    c = pair["cond"]
    t3_cond = T3Cond(speaker_emb=c["speaker_emb"].to(device), cond_prompt_speech_tokens=c["cond_prompt_speech_tokens"].to(device),
                     emotion_adv=float(c["emotion_adv"]) * torch.ones(1, 1, 1, device=device))
    cond_emb = t3.prepare_conditioning(t3_cond)  # speaker (1) + perceiver(prompt) (32) + emotion (1)
    text = pair["text_tokens"][None].to(device)
    text_emb = t3.text_emb(text) + t3.text_pos_emb(text)
    return torch.cat([cond_emb, text_emb], dim=1)


def sequence_logprobs(t3, prefix: torch.Tensor, blocks: list[tuple[list[int], list[int], int]], device: str):
    """Sum of teacher-forced log-probs of the scored speech tokens for B blocks that share one prefix. Right padding needs no
    attention mask: the backbone is causal, so real positions never see the padding."""
    B, Ls = len(blocks), max(len(b[0]) for b in blocks)
    ids = torch.zeros(B, Ls, dtype=torch.long)
    pos = torch.zeros(B, Ls, dtype=torch.long)
    mask = torch.zeros(B, Ls - 1, dtype=torch.bool)
    for i, (b_ids, b_pos, first) in enumerate(blocks):
        n = len(b_ids)
        ids[i, :n], pos[i, :n] = torch.tensor(b_ids), torch.tensor(b_pos)
        mask[i, first:n - 1] = True
    ids, pos, mask = ids.to(device), pos.to(device), mask.to(device)
    speech = t3.speech_emb(ids) + t3.speech_pos_emb.get_fixed_embedding(pos)  # (B, Ls, dim)
    embeds = torch.cat([prefix.expand(B, -1, -1), speech], dim=1)
    out = t3.tfmr(inputs_embeds=embeds, use_cache=False, output_hidden_states=True)
    hidden = out.hidden_states[-1][:, prefix.size(1):, :]  # speech block only (as t3.py:161-176 / t3_hf_backend.py:103)
    logits = t3.speech_head(hidden).float()  # (B, Ls, 8194)
    logp = F.log_softmax(logits[:, :-1], dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)  # position k predicts ids[k+1]
    logp = logp.masked_fill(~mask, 0.0)
    return logp.sum(-1), mask.sum(-1)


def pair_logprobs(t3, pair: dict, hp, args, device: str):
    prefix = prefix_embedding(t3, pair, device)
    blocks = [speech_block(pair["chosen"], hp, args.bos_mode, not args.no_score_eos),
              speech_block(pair["rejected"], hp, args.bos_mode, not args.no_score_eos)]
    lp, n = sequence_logprobs(t3, prefix, blocks, device)
    return lp[0], lp[1], n[0], n[1]


def select_trainable(t3, last_layers: int) -> list[nn.Parameter]:
    """Every parameter (default), or only the last K backbone layers + final norm + speech_head. The frozen prefix then keeps
    no activations for backward and no optimizer state."""
    if last_layers <= 0:
        return list(t3.parameters())
    keep: set[int] = set()
    for layer in t3.tfmr.layers[-last_layers:]:
        keep.update(id(p) for p in layer.parameters())
    keep.update(id(p) for p in t3.tfmr.norm.parameters())
    keep.update(id(p) for p in t3.speech_head.parameters())
    params = []
    for p in t3.parameters():
        p.requires_grad_(id(p) in keep)
        if id(p) in keep:
            params.append(p)
    return params


def disable_dropout(model: nn.Module) -> None:
    """The Llama backbone has no dropout; the perceiver's attention has 0.1 (perceiver.py:56-63, 98). Off, so that policy and
    reference see the same conditioning and the DPO margin starts at exactly zero."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout_rate"):
            m.dropout_rate = 0.0


def autocast(device: str, precision: str):
    if device == "cuda" and precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def verify_layout(t3, pair: dict, hp, device: str, n_check: int = 24) -> dict:
    """The teacher-forced logits used for the DPO log-probs must equal the logits the incremental sampler of T3.inference()
    computes for the same tokens (same double BOS, same positions, KV cache). Also checks hidden_states[-1] == last_hidden_state."""
    toks = pair["chosen"].tolist()
    if toks and toks[-1] == hp.stop_speech_token:
        toks = toks[:-1]
    toks = toks[:n_check]
    # teacher-forced (this script)
    prefix = prefix_embedding(t3, pair, device)
    ids, pos, first = speech_block(torch.tensor(toks), hp, "inference", score_eos=False)
    ids_t, pos_t = torch.tensor([ids], device=device), torch.tensor([pos], device=device)
    speech = t3.speech_emb(ids_t) + t3.speech_pos_emb.get_fixed_embedding(pos_t)
    out = t3.tfmr(inputs_embeds=torch.cat([prefix, speech], dim=1), use_cache=False, output_hidden_states=True)
    norm_diff = (out.hidden_states[-1] - out.last_hidden_state).abs().max().item()
    tf = t3.speech_head(out.hidden_states[-1][0, prefix.size(1) + first: prefix.size(1) + len(ids) - 1])  # (T, V): row j predicts toks[j]
    # incremental, as T3.inference() (batch 1, no CFG): t3.py:259-268, 319-327, 340-347, 392-408
    from chatterbox.models.t3.modules.cond_enc import T3Cond  # noqa: PLC0415

    c = pair["cond"]
    t3_cond = T3Cond(speaker_emb=c["speaker_emb"].to(device), cond_prompt_speech_tokens=c["cond_prompt_speech_tokens"].to(device),
                     emotion_adv=float(c["emotion_adv"]) * torch.ones(1, 1, 1, device=device))
    text = pair["text_tokens"][None].to(device)
    embeds, len_cond = t3.prepare_input_embeds(t3_cond=t3_cond, text_tokens=text, cfg_weight=0.0,
                                               speech_tokens=torch.full((1, 1), hp.start_speech_token, device=device))
    prefix_diff = (embeds[:, :prefix.size(1)] - prefix).abs().max().item()
    bos = torch.tensor([[hp.start_speech_token]], device=device)
    bos_embed = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
    out = t3.tfmr(inputs_embeds=torch.cat([embeds, bos_embed], dim=1), use_cache=True, output_hidden_states=True)
    past, rows = out.past_key_values, [t3.speech_head(out.hidden_states[-1][:, -1])]
    for i, tok in enumerate(toks[:-1]):  # feeding s_{i+1} at position i+1 yields the logits that predict s_{i+2}
        emb = t3.speech_emb(torch.tensor([[tok]], device=device)) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
        out = t3.tfmr(inputs_embeds=emb, past_key_values=past, use_cache=True, output_hidden_states=True)
        past = out.past_key_values
        rows.append(t3.speech_head(out.hidden_states[-1][:, -1]))
    inc = torch.cat(rows, 0)
    logit_diff = (inc - tf).abs().max().item()
    argmax_agree = float((inc.argmax(-1) == tf.argmax(-1)).float().mean().item())
    return {"tokens_checked": len(toks), "len_cond": int(len_cond), "len_text": int(text.size(1)), "speech_block_start": int(prefix.size(1)),
            "prefix_max_abs_diff": prefix_diff, "logits_max_abs_diff": logit_diff, "logits_scale": float(tf.abs().max().item()),
            "argmax_agreement": argmax_agree, "hidden_states[-1]_vs_last_hidden_state": norm_diff}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True, help="gen_candidates.py pairs.jsonl (token/cond paths relative to its dir)")
    parser.add_argument("--init-t3", required=True, help="best/ dir (or T3 safetensors) to start from")
    parser.add_argument("--out", required=True, help="run dir: best/ (export), log.jsonl, summary.json")
    parser.add_argument("--model-dir", help="base model files, only for the tokenizer fallback (default: HF cache)")
    parser.add_argument("--language-token", default="az")
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-7)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=0, help="linear warm-up, then constant lr")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=100, help="re-export best/ every N optimizer steps")
    parser.add_argument("--keep-steps", action="store_true", help="also keep step-N/ copies at every save")
    parser.add_argument("--batch-pairs", type=int, default=2, help="pairs per micro-batch (each pair = one forward of 2 sequences)")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto", help="auto: bf16 autocast on cuda, fp32 elsewhere")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, default=0, help="use only the first K pairs (smoke tests)")
    parser.add_argument("--bos-mode", choices=["inference", "single"], default="inference",
                        help="inference: [BOS, BOS, s1..] as T3.inference() feeds it; single: [BOS, s1..] as T3.forward()/train_t3.py")
    parser.add_argument("--no-score-eos", action="store_true", help="do not score the EOS token (default: scored when the sampler emitted it)")
    parser.add_argument("--live-ref", action="store_true", help="keep a frozen copy of the model instead of precomputing reference log-probs")
    parser.add_argument("--sft-weight", type=float, default=0.0, help="add w * NLL/token of the chosen sequence (RPO-style regulariser)")
    parser.add_argument("--dropout", action="store_true", help="keep the perceiver attention dropout active in the policy")
    parser.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing in the backbone")
    parser.add_argument("--train-last-layers", type=int, default=0, help="0 = all parameters; K = last K backbone layers + norm + speech_head")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--verify-layout", action="store_true", help="check the teacher-forced logits against the incremental sampler and exit")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from chatterbox.models.t3 import T3  # noqa: PLC0415
    from chatterbox.models.t3.modules.t3_config import T3Config  # noqa: PLC0415

    device = pick_device(args.device)
    precision = ("bf16" if device == "cuda" else "fp32") if args.precision == "auto" else args.precision
    if device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
    out, init = Path(args.out), Path(args.init_t3)
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(Path(args.pairs), args.max_pairs)
    assert pairs, "no pairs"
    hp = T3Config.multilingual()
    policy = T3(hp)
    policy.load_state_dict(load_t3_state(init), strict=True)
    policy.to(device)
    tok_path = init / TOKENIZER_FILE if init.is_dir() and (init / TOKENIZER_FILE).exists() else \
        tokenizer_json(resolve_model_dir(args.model_dir), args.language_token, out / "tokenizer")
    n_params = sum(p.numel() for p in policy.parameters())
    params = select_trainable(policy, args.train_last_layers)
    print(json.dumps({"device": device, "precision": precision, "pairs": len(pairs), "init_t3": str(init), "params_m": round(n_params / 1e6, 1),
                      "trainable_m": round(sum(p.numel() for p in params) / 1e6, 1), "train_last_layers": args.train_last_layers,
                      "bos_mode": args.bos_mode, "score_eos": not args.no_score_eos, "beta": args.beta, "lr": args.lr,
                      "effective_pairs_per_step": args.batch_pairs * args.grad_accum}), flush=True)

    if args.verify_layout:
        policy.eval()
        print(json.dumps({"verify_layout": verify_layout(policy, pairs[0], hp, device)}))
        return

    # Reference log-probs: frozen initial weights, no dropout, no grad.
    policy.eval()
    ref_model = None
    if args.live_ref:
        ref_model = copy.deepcopy(policy).requires_grad_(False)
    t0 = time.time()
    with torch.no_grad():
        for pair in pairs:
            with autocast(device, precision):
                lp_w, lp_l, n_w, n_l = pair_logprobs(policy, pair, hp, args, device)
            pair["ref"] = (lp_w.item(), lp_l.item())
            pair["n_tokens"] = (int(n_w.item()), int(n_l.item()))
    print(json.dumps({"ref_logprobs": "precomputed" if ref_model is None else "live", "seconds": round(time.time() - t0, 1),
                      "ref_logp_per_token_chosen": round(sum(p["ref"][0] / p["n_tokens"][0] for p in pairs) / len(pairs), 4),
                      "ref_logp_per_token_rejected": round(sum(p["ref"][1] / p["n_tokens"][1] for p in pairs) / len(pairs), 4)}), flush=True)
    if device == "mps":
        torch.mps.empty_cache()

    policy.train()  # HF gradient checkpointing only runs in training mode
    if not args.dropout:
        disable_dropout(policy)
    if args.grad_ckpt:
        policy.tfmr.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # foreach=False: the multi-tensor kernels allocate parameter-sized temporaries, which is what tips a 16 GB Mac into swap.
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay, foreach=False)

    def lr_at(step: int) -> float:
        return args.lr * min(1.0, step / args.warmup_steps) if args.warmup_steps else args.lr

    def ref_logprobs(pair: dict):
        if ref_model is None:
            return pair["ref"]
        with torch.no_grad(), autocast(device, precision):
            lp_w, lp_l, _, _ = pair_logprobs(ref_model, pair, hp, args, device)
        return lp_w.item(), lp_l.item()

    def export_now(step: int, extra: dict) -> None:
        info = {"step": step, "stage": "dpo", "init_t3": str(init), "pairs": str(Path(args.pairs)), "n_pairs": len(pairs), **extra,
                "dpo": {"beta": args.beta, "lr": args.lr, "bos_mode": args.bos_mode, "score_eos": not args.no_score_eos,
                        "sft_weight": args.sft_weight, "precision": precision, "batch_pairs": args.batch_pairs, "grad_accum": args.grad_accum,
                        "train_last_layers": args.train_last_layers},
                "args": vars(args)}
        export(policy, tok_path, out / "best", info)
        if args.keep_steps:
            export(policy, tok_path, out / f"step-{step}", info)

    order: list[dict] = []
    rng = random.Random(args.seed)
    log = (out / "log.jsonl").open("a", encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    running = {"acc": [], "margin": []}
    started = time.time()
    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "margin": 0.0, "reward_w": 0.0, "reward_l": 0.0, "lp_w_tok": 0.0, "lp_l_tok": 0.0, "correct": 0, "n": 0}
        for _ in range(args.grad_accum):
            batch = []
            while len(batch) < args.batch_pairs:
                if not order:
                    order = pairs[:]
                    rng.shuffle(order)
                batch.append(order.pop())
            micro_loss = 0.0
            for pair in batch:
                with autocast(device, precision):
                    lp_w, lp_l, n_w, _ = pair_logprobs(policy, pair, hp, args, device)
                ref_w, ref_l = ref_logprobs(pair)
                reward_w, reward_l = args.beta * (lp_w - ref_w), args.beta * (lp_l - ref_l)  # implicit rewards
                margin = reward_w - reward_l
                loss = -F.logsigmoid(margin)
                if args.sft_weight:
                    loss = loss + args.sft_weight * (-lp_w / n_w)
                micro_loss = micro_loss + loss / len(batch)
                acc["loss"] += loss.item()
                acc["margin"] += margin.item()
                acc["reward_w"] += reward_w.item()
                acc["reward_l"] += reward_l.item()
                acc["lp_w_tok"] += lp_w.item() / pair["n_tokens"][0]
                acc["lp_l_tok"] += lp_l.item() / pair["n_tokens"][1]
                acc["correct"] += int(margin.item() > 0)
                acc["n"] += 1
            (micro_loss / args.grad_accum).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        n = acc["n"]
        row = {"step": step, "loss": round(acc["loss"] / n, 5), "reward_margin": round(acc["margin"] / n, 5),
               "acc": round(acc["correct"] / n, 3), "reward_chosen": round(acc["reward_w"] / n, 5), "reward_rejected": round(acc["reward_l"] / n, 5),
               "logp_tok_chosen": round(acc["lp_w_tok"] / n, 4), "logp_tok_rejected": round(acc["lp_l_tok"] / n, 4),
               "grad_norm": round(grad_norm, 4), "lr": lr_at(step), "pairs": n, "step_s": round(time.time() - t_step, 1),
               "elapsed_min": round((time.time() - started) / 60, 2)}
        running["acc"].append(row["acc"])
        running["margin"].append(row["reward_margin"])
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % args.log_every == 0 or step == args.max_steps:
            print(json.dumps(row), flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.max_steps:
            export_now(step, {"running_acc": round(sum(running["acc"][-50:]) / len(running["acc"][-50:]), 3)})
            print(json.dumps({"export": str(out / "best"), "step": step}), flush=True)

    # Final pass over every pair (no grad, dropout off) = implicit accuracy of the trained policy on the preference set.
    policy.eval()
    margins = []
    with torch.no_grad():
        for pair in pairs:
            with autocast(device, precision):
                lp_w, lp_l, _, _ = pair_logprobs(policy, pair, hp, args, device)
            ref_w, ref_l = ref_logprobs(pair)
            margins.append(args.beta * ((lp_w.item() - ref_w) - (lp_l.item() - ref_l)))
    final = {"steps": args.max_steps, "pairs": len(pairs), "train_acc": round(sum(m > 0 for m in margins) / len(margins), 3),
             "train_margin_mean": round(sum(margins) / len(margins), 5), "last_loss": row["loss"],
             "minutes": round((time.time() - started) / 60, 2), "device": device, "precision": precision}
    export_now(args.max_steps, final)
    (out / "summary.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    print(json.dumps({"final": final, "export": str(out / "best")}))


if __name__ == "__main__":
    main()
