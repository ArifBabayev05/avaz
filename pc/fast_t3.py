"""Fast T3 decoding for Chatterbox Multilingual: the same sampling loop as chatterbox's T3.inference, ~3x faster.

The stock loop runs the 30-layer Llama through HuggingFace once per speech token with output_attentions=True: every
layer falls back to eager attention, returns its attention map and all hidden states, and the alignment analyzer's
hooks copy three attention maps to the CPU. At batch 2 (CFG) a step is launch-bound, ~15 ms on an RTX 4070 SUPER.

Here the decoder step is our own code over the same weights (the model's own norm/proj/MLP modules, its rotary table,
a static KV cache), captured once into a CUDA graph and replayed per token. It also computes the three attention rows
the alignment analyzer reads (layers 12/13/9, heads 15/11/2, conditional batch), so the analyzer (with every patch
cb_models / the tts-server installed into it: relaxed repetition guard, short-text guard) runs unchanged on them.
Sampling (CFG mix, analyzer, repetition penalty, temperature, min-p, top-p, multinomial) is the stock code too.
Outputs are not bit-identical (SDPA vs eager attention rounding) but come from the same distribution.

Usage: install(t3) replaces t3.inference (keeps the original as t3._slow_inference; texts that do not fit the static
cache fall back to it). verify(t3, ...) compares logits against the HuggingFace path.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

log = logging.getLogger("fast_t3")

ALIGNED_HEADS = [(12, 15), (13, 11), (9, 2)]  # chatterbox alignment_stream_analyzer.LLAMA_ALIGNED_HEADS


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class FastT3:
    def __init__(self, t3, max_len: int = 1024, share: "FastT3 | None" = None, fuse: bool = True, compile: bool = False):
        """share: another FastT3 of the same architecture whose KV cache this one reuses (the tts-server runs its two
        T3s on one GPU thread, never at the same time; the fp32 cache is ~1 GB at max_len 1024)."""
        self.t3 = t3
        self.tf = t3.tfmr
        cfg = self.tf.config
        self.L, self.H, self.KV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.C = cfg.hidden_size
        p = next(self.tf.parameters())
        self.dev, self.dtype = p.device, p.dtype
        self.max_len = max_len
        self.scale = self.D ** -0.5
        with torch.inference_mode():  # every buffer is only touched inside inference_mode (inference(), verify())
            pos = torch.arange(max_len, device=self.dev)[None]
            cos, sin = self.tf.rotary_emb(torch.zeros(1, 1, self.C, device=self.dev, dtype=self.dtype), pos)
            self.cos, self.sin = cos[0].to(self.dtype), sin[0].to(self.dtype)  # (max_len, D)
            shape = (self.L, 2, self.KV, max_len, self.D)
            if share is not None and share.k.shape == shape and share.k.dtype == self.dtype and share.dev == self.dev:
                self.k, self.v = share.k, share.v
            else:
                self.k = torch.zeros(shape, device=self.dev, dtype=self.dtype)
                self.v = torch.zeros(shape, device=self.dev, dtype=self.dtype)
            self.ar = torch.arange(max_len, device=self.dev)
            # static graph inputs / outputs
            self.x_in = torch.zeros(2, 1, self.C, device=self.dev, dtype=self.dtype)
            self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.logits_out = None
        self.rows_out = None
        self.graph = None
        self.heads = {layer: head for layer, head in ALIGNED_HEADS}
        # q/k/v and gate/up as one matmul each: a decode step is launch-bound (~750 kernels), not bandwidth-bound.
        # Copies of the weights (+0.35 GB per T3 in bf16), so the model's own modules stay untouched; a T3 whose weights
        # are reloaded after install() needs a new FastT3.
        self.fused = None
        if fuse and all(getattr(lyr.self_attn.q_proj, "bias", None) is None and getattr(lyr.mlp.gate_proj, "bias", None) is None
                        for lyr in self.tf.layers):
            with torch.inference_mode():
                self.fused = [(torch.cat([lyr.self_attn.q_proj.weight, lyr.self_attn.k_proj.weight,
                                          lyr.self_attn.v_proj.weight], 0).contiguous(),
                               torch.cat([lyr.mlp.gate_proj.weight, lyr.mlp.up_proj.weight], 0).contiguous())
                              for lyr in self.tf.layers]
        self.compile = compile

    # ------------------------------------------------------------------ transformer
    def _forward(self, x, positions, causal_len=None):
        """x (2, T, C) at `positions` (T,) long. Prefill when causal_len (= T, cache empty before), else one decode step.
        Returns logits (2, V) of the last position and the three analyzer rows/maps (conditional batch)."""
        T = x.size(1)
        cos = self.cos.index_select(0, positions)  # (T, D)
        sin = self.sin.index_select(0, positions)
        if causal_len is None:
            mask = torch.where(self.ar <= positions[-1], 0.0, float("-inf")).to(self.dtype)[None, None, None, :]
        rows = {}
        nq, nkv = self.H * self.D, self.KV * self.D
        for li, layer in enumerate(self.tf.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            if self.fused is not None:
                q, k, v = F.linear(h, self.fused[li][0]).split((nq, nkv, nkv), dim=-1)
            else:
                q, k, v = a.q_proj(h), a.k_proj(h), a.v_proj(h)
            q = q.reshape(2, T, self.H, self.D).transpose(1, 2)
            k = k.reshape(2, T, self.KV, self.D).transpose(1, 2)
            v = v.reshape(2, T, self.KV, self.D).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self.k[li].index_copy_(2, positions, k)
            self.v[li].index_copy_(2, positions, v)
            if causal_len is not None:
                K, V = self.k[li, :, :, :T], self.v[li, :, :, :T]
                if self.KV != self.H:
                    K = K.repeat_interleave(self.H // self.KV, dim=1)
                    V = V.repeat_interleave(self.H // self.KV, dim=1)
                o = F.scaled_dot_product_attention(q, K, V, is_causal=True, scale=self.scale)
                if li in self.heads:
                    hq = self.heads[li]
                    s = (q[0, hq] @ K[0, hq].transpose(0, 1)) * self.scale  # (T, T)
                    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=self.dev).triu(1), float("-inf"))
                    rows[li] = torch.softmax(s.float(), dim=-1)
            else:
                K, V = self.k[li], self.v[li]
                if self.KV != self.H:
                    K = K.repeat_interleave(self.H // self.KV, dim=1)
                    V = V.repeat_interleave(self.H // self.KV, dim=1)
                o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=self.scale)
                if li in self.heads:
                    hq = self.heads[li]
                    s = (q[0, hq] @ K[0, hq].transpose(0, 1)) * self.scale + mask[0, 0]  # (1, max_len)
                    rows[li] = torch.softmax(s.float(), dim=-1)
            o = o.transpose(1, 2).reshape(2, T, self.H * self.D)
            x = x + a.o_proj(o)
            h = layer.post_attention_layernorm(x)
            if self.fused is not None:
                g, u = F.linear(h, self.fused[li][1]).chunk(2, dim=-1)
                x = x + layer.mlp.down_proj(layer.mlp.act_fn(g) * u)
            else:
                x = x + layer.mlp(h)
        logits = self.t3.speech_head(self.tf.norm(x[:, -1:, :]))[:, 0, :]  # (2, V)
        return logits, [rows[layer] for layer, _ in ALIGNED_HEADS]

    def _step_body(self):
        logits, rows = self._forward(self.x_in, self.pos)
        if self.logits_out is None:
            self.logits_out = torch.empty_like(logits)
            self.rows_out = torch.empty(len(rows), self.max_len, device=self.dev, dtype=torch.float32)
        self.logits_out.copy_(logits)
        self.rows_out.copy_(torch.cat(rows, dim=0))

    def _capture(self):
        if self.compile:  # Triton kernels for the elementwise chains (rotary, norms, residuals); still one CUDA graph
            self._step_body = torch.compile(self._step_body, mode="max-autotune-no-cudagraphs", dynamic=False)
        self.pos.fill_(self.max_len - 1)  # warm-up writes land in a slot every request overwrites before use
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step_body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step_body()
        self.graph = g

    def step(self, emb, position: int):
        self.x_in.copy_(emb)
        self.pos.fill_(position)
        if self.dev.type == "cuda":
            if self.graph is None:
                self._capture()
                self.x_in.copy_(emb)
                self.pos.fill_(position)
            self.graph.replay()
        else:
            self._step_body()
        return self.logits_out, self.rows_out

    # ------------------------------------------------------------------ sampling loop (chatterbox T3.inference)
    @torch.inference_mode()
    def inference(self, *, t3_cond, text_tokens, initial_speech_tokens=None, prepend_prompt_speech_tokens=None,
                  num_return_sequences=1, max_new_tokens=None, stop_on_eos=True, do_sample=True, temperature=0.8,
                  top_p=0.95, min_p=0.05, length_penalty=1.0, repetition_penalty=1.2, cfg_weight=0.5):
        from chatterbox.models.t3 import t3 as t3_module  # noqa: PLC0415 - the (possibly patched) analyzer factory
        from transformers.generation.logits_process import (MinPLogitsWarper,  # noqa: PLC0415
                                                            RepetitionPenaltyLogitsProcessor, TopPLogitsWarper)

        t3 = self.t3
        max_new_tokens = max_new_tokens or t3.hp.max_speech_tokens
        if any(torch.is_tensor(v) and v.is_floating_point() and v.dtype != self.dtype for v in vars(t3_cond).values()):
            import copy  # noqa: PLC0415 - a bf16 T3 gets fp32 conditionals from prepare_conditionals(); T3Cond.to() is in place
            t3_cond = copy.copy(t3_cond).to(dtype=self.dtype)
        t3_module._ensure_BOT_EOT(text_tokens, t3.hp)
        text_tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=self.dev)
        if initial_speech_tokens is None:
            initial_speech_tokens = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
        embeds, len_cond = t3.prepare_input_embeds(t3_cond=t3_cond, text_tokens=text_tokens,
                                                   speech_tokens=initial_speech_tokens, cfg_weight=cfg_weight)
        bos_token = torch.tensor([[t3.hp.start_speech_token]], dtype=torch.long, device=self.dev)
        bos_embed = t3.speech_emb(bos_token) + t3.speech_pos_emb.get_fixed_embedding(0)
        inputs_embeds = torch.cat([embeds, torch.cat([bos_embed, bos_embed])], dim=1).to(self.dtype)
        T0 = inputs_embeds.size(1)
        if T0 + max_new_tokens > self.max_len:
            # engine.generate() asks for 1000 tokens (a 40 s runaway guard). The longest plausible take of this text
            # (the tts-server's token_cap: 25 tok/s x (2 s + 0.15 s/char) + 10) still fitting the cache, the guard
            # becomes the cache size; otherwise the stock loop runs.
            plausible = int(60 + 3.75 * text_tokens.size(-1))
            if T0 + plausible <= self.max_len:
                max_new_tokens = self.max_len - T0
        if embeds.size(0) != 2 or T0 + max_new_tokens > self.max_len or prepend_prompt_speech_tokens is not None:
            return t3._slow_inference(t3_cond=t3_cond, text_tokens=text_tokens, max_new_tokens=max_new_tokens,
                                      temperature=temperature, top_p=top_p, min_p=min_p,
                                      repetition_penalty=repetition_penalty, cfg_weight=cfg_weight)
        analyzer = None
        if t3.hp.is_multilingual:
            analyzer = self._analyzer(t3_module, (len_cond, len_cond + text_tokens.size(-1)))

        positions = torch.arange(T0, device=self.dev)
        logits_step, maps = self._forward(inputs_embeds, positions, causal_len=T0)
        if analyzer is not None:
            analyzer.last_aligned_attns = [m.cpu() for m in maps]  # (T0, T0) each, as the stock hook stores them

        generated_ids = bos_token.clone()
        predicted = []
        top_p_warper = TopPLogitsWarper(top_p=top_p)
        min_p_warper = MinPLogitsWarper(min_p=min_p)
        repetition_penalty_processor = RepetitionPenaltyLogitsProcessor(penalty=float(repetition_penalty))
        cfg = torch.as_tensor(cfg_weight, device=self.dev, dtype=logits_step.dtype)
        for i in range(max_new_tokens):
            cond, uncond = logits_step[0:1, :], logits_step[1:2, :]
            logits = cond + cfg * (cond - uncond)
            if analyzer is not None:
                last_token = generated_ids[0, -1].item() if len(generated_ids[0]) > 0 else None
                logits = analyzer.step(logits, next_token=last_token)
            ids_for_proc = generated_ids[:1, ...]
            logits = repetition_penalty_processor(ids_for_proc, logits)
            if temperature != 1.0:
                logits = logits / temperature
            logits = min_p_warper(ids_for_proc, logits)
            logits = top_p_warper(ids_for_proc, logits)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            predicted.append(next_token)
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            if next_token.view(-1) == t3.hp.stop_speech_token:
                break
            emb = t3.speech_emb(next_token) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
            logits_step, rows = self.step(torch.cat([emb, emb]).to(self.dtype), T0 + i)
            if analyzer is not None:
                rows = rows[:, :T0 + i + 1].cpu()
                analyzer.last_aligned_attns = [rows[n:n + 1] for n in range(rows.size(0))]  # (1, Ti) each
        return torch.cat(predicted, dim=1)

    def _analyzer(self, t3_module, text_slice):
        """The (patched) stock analyzer, minus the attention spies it installs: their hooks and the eager/output_attentions
        config switch only serve the HuggingFace path; here the rows come from _forward."""
        tf = self.tf
        layers = [layer.self_attn for layer in tf.layers]
        before = [set(m._forward_hooks) for m in layers]
        cfg_state = (getattr(tf.config, "output_attentions", None), getattr(tf.config, "_attn_implementation", None))
        analyzer = t3_module.AlignmentStreamAnalyzer(tf, None, text_tokens_slice=text_slice, alignment_layer_idx=9,
                                                     eos_idx=self.t3.hp.stop_speech_token)
        for m, keep in zip(layers, before):
            for key in [k for k in m._forward_hooks if k not in keep]:
                for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called"):
                    getattr(m, name, {}).pop(key, None)
        if cfg_state[0] is not None:
            tf.config.output_attentions = cfg_state[0]
        if cfg_state[1] is not None:
            try:
                tf.config._attn_implementation = cfg_state[1]
            except Exception:  # noqa: BLE001 - read-only on some transformers versions
                pass
        return analyzer


def install(t3, max_len: int = 1024, share: FastT3 | None = None) -> FastT3:
    """Replace t3.inference with the fast loop (idempotent); the stock one stays as t3._slow_inference."""
    if getattr(t3, "_fast", None) is not None:
        return t3._fast
    fast = FastT3(t3, max_len=max_len, share=share)
    t3._slow_inference = t3.inference
    t3.inference = fast.inference
    t3._fast = fast
    return fast


@torch.inference_mode()
def verify(t3, t3_cond, text_tokens, steps: int = 20, cfg_weight: float = 0.5) -> dict:
    """Max |logit difference| between the fast path and HuggingFace's Llama (sdpa) on a prefill + `steps` greedy steps."""
    from transformers import DynamicCache  # noqa: PLC0415

    fast = t3._fast if getattr(t3, "_fast", None) is not None else FastT3(t3)
    text_tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=fast.dev)
    init = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
    embeds, _ = t3.prepare_input_embeds(t3_cond=t3_cond, text_tokens=text_tokens, speech_tokens=init, cfg_weight=cfg_weight)
    bos = torch.tensor([[t3.hp.start_speech_token]], dtype=torch.long, device=fast.dev)
    be = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
    x = torch.cat([embeds, torch.cat([be, be])], dim=1).to(fast.dtype)
    T0 = x.size(1)
    cache = DynamicCache()
    out = t3.tfmr(inputs_embeds=x, past_key_values=cache, use_cache=True)
    ref = t3.speech_head(out.last_hidden_state[:, -1, :])
    mine, _ = fast._forward(x, torch.arange(T0, device=fast.dev), causal_len=T0)
    diffs = [float((ref - mine).abs().max())]
    for i in range(steps):
        tok = ref[0:1].argmax(-1, keepdim=True)
        e = t3.speech_emb(tok) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
        e = torch.cat([e, e]).to(fast.dtype)
        out = t3.tfmr(inputs_embeds=e, past_key_values=cache, use_cache=True)
        ref = t3.speech_head(out.last_hidden_state[:, -1, :])
        mine, _ = fast.step(e, T0 + i)
        diffs.append(float((ref - mine).abs().max()))
    return {"max_abs_diff": max(diffs), "prefill_diff": diffs[0], "ref_scale": float(ref.abs().max())}
