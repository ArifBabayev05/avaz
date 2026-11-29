"""Convert a Hugging Face Whisper checkpoint (our fine-tuned ASR soup, e.g. azcall-asr-soup-v124-hf) to the mlx-whisper
format (config.json + weights.safetensors), so the live agent can transcribe on the Apple GPU instead of the CPU.

Name mapping follows mlx-examples/whisper/convert.py (hf_to_pt): model.encoder.layers.N.self_attn.q_proj -> encoder.blocks.N.
attn.query, ...; conv weights are transposed to MLX's (out, kernel, in); the encoder's sinusoidal positions are computed by
mlx-whisper (dropped here); proj_out is tied to the token embedding (dropped).
Usage: convert_hf_whisper_to_mlx.py <hf_dir> <out_dir> [--dtype float16]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def remap(k: str) -> str:
    k = k.replace("model.", "", 1) if k.startswith("model.") else k
    for a, b in ((".layers", ".blocks"), (".self_attn_layer_norm", ".attn_ln"), (".self_attn", ".attn"),
                 (".encoder_attn_layer_norm", ".cross_attn_ln"), (".encoder_attn.", ".cross_attn."),
                 (".final_layer_norm", ".mlp_ln"), (".q_proj", ".query"), (".k_proj", ".key"), (".v_proj", ".value"),
                 (".out_proj", ".out"), (".fc1", ".mlp1"), (".fc2", ".mlp2"),
                 ("decoder.embed_positions.weight", "decoder.positional_embedding"),
                 ("decoder.embed_tokens", "decoder.token_embedding"), ("encoder.layer_norm", "encoder.ln_post"),
                 ("decoder.layer_norm", "decoder.ln")):
        k = k.replace(a, b)
    return k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    a = ap.parse_args()
    import mlx.core as mx  # noqa: PLC0415

    src, out = Path(a.hf_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = json.loads((src / "config.json").read_text())
    dims = {"n_mels": c["num_mel_bins"], "n_audio_ctx": c["max_source_positions"], "n_audio_state": c["d_model"],
            "n_audio_head": c["encoder_attention_heads"], "n_audio_layer": c["encoder_layers"], "n_vocab": c["vocab_size"],
            "n_text_ctx": c["max_target_positions"], "n_text_state": c["d_model"],
            "n_text_head": c["decoder_attention_heads"], "n_text_layer": c["decoder_layers"]}
    weights = {}
    for f in sorted(src.glob("*.safetensors")):
        weights.update(mx.load(str(f)))
    dt = mx.float16 if a.dtype == "float16" else mx.float32
    conv = {}
    for k, v in weights.items():
        if k in ("proj_out.weight",) or k.endswith("encoder.embed_positions.weight"):
            continue
        nk = remap(k)
        if ".conv" in nk and nk.endswith(".weight"):
            v = v.swapaxes(1, 2)  # torch (out, in, k) -> mlx (out, k, in)
        conv[nk] = v.astype(dt)
    mx.save_safetensors(str(out / "weights.safetensors"), conv)
    (out / "config.json").write_text(json.dumps({**dims, "model_type": "whisper"}, indent=1))
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "generation_config.json"):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    print(json.dumps({"tensors": len(conv), **dims}))


if __name__ == "__main__":
    main()
