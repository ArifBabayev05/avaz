"""Offline feature extraction for T3 fine-tuning (chatterbox-finetuning's mandatory preprocessing) -> <data>/preprocess/<id>.pt

Each .pt holds speech_tokens (25 Hz S3 tokens + stop token), speaker_emb (voice encoder, 256-d), prompt_tokens
(first 3 s = 75 tokens) and text_tokens ([tr]/[az] tag + graphemes, without SOT/EOT): the same keys the toolkit's
preprocess_dataset_ljspeech() writes, so its dataset.py reads them too. S3Gen and the voice encoder stay frozen.
Resumable (skips ids already done). Runs on cuda (Colab), mps or cpu.
Usage: precompute_tokens.py --data work/tts-data/chatterbox-v1 [--model-dir DIR] [--language-token tr] [--device auto] [--batch 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cb_models import pick_device, resolve_model_dir, tokenizer_json  # noqa: E402
from feature_contract import ensure_feature_recipe, text_for_tokenizer  # noqa: E402

PROMPT_SEC = 3.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="prepare_data.py output dir")
    parser.add_argument("--model-dir", help="dir with ve.pt, s3gen.pt, tokenizer json (default: HF cache)")
    parser.add_argument("--language-token", default="tr")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--feature-dir", help="separate output for a new tokenization recipe (default: DATA/preprocess)")
    parser.add_argument("--fix-dotless-i", action="store_true",
                        help="preserve initial ı; use a fresh feature dir and enable the matching inference switch after training")
    args = parser.parse_args()

    import torch  # noqa: PLC0415
    from chatterbox.models.s3gen import S3Gen  # noqa: PLC0415
    from chatterbox.models.s3tokenizer import S3_SR  # noqa: PLC0415
    from chatterbox.models.t3.modules.t3_config import T3Config  # noqa: PLC0415
    from chatterbox.models.tokenizers import MTLTokenizer  # noqa: PLC0415
    from chatterbox.models.voice_encoder import VoiceEncoder  # noqa: PLC0415
    from chatterbox.mtl_tts import punc_norm  # noqa: PLC0415

    data = Path(args.data)
    out = Path(args.feature_dir) if args.feature_dir else data / "preprocess"
    out.mkdir(parents=True, exist_ok=True)
    recipe = ensure_feature_recipe(out, data/"manifest.jsonl", language=args.language_token,
                                   fix_dotless_i=args.fix_dotless_i)
    rows = [json.loads(l) for l in (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    pending = [r for r in rows if not (out / f"{r['id']}.pt").exists()]
    if args.limit:
        pending = pending[: args.limit]
    pending.sort(key=lambda r: r["duration"])
    print(json.dumps({"rows": len(rows), "pending": len(pending), "feature_recipe": recipe}))
    if not pending:
        return

    device = pick_device(args.device)
    base = resolve_model_dir(args.model_dir)
    tok_path = tokenizer_json(base, args.language_token, data / "tokenizer")
    tokenizer = MTLTokenizer(str(tok_path))
    s3gen = S3Gen()
    s3gen.load_state_dict(torch.load(base / "s3gen.pt", map_location="cpu", weights_only=True))
    s3_tokenizer = s3gen.tokenizer.to(device).eval()
    del s3gen
    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(base / "ve.pt", map_location="cpu", weights_only=True))
    ve.to(device).eval()
    stop_token = T3Config.multilingual().stop_speech_token
    prompt_len = int(PROMPT_SEC * S3_SR)
    started, done = time.time(), 0

    for start in range(0, len(pending), args.batch):
        batch = pending[start: start + args.batch]
        wavs = []
        for r in batch:
            x, sr = sf.read(data / r["audio"], dtype="float32")
            assert sr == S3_SR, (r["audio"], sr)
            wavs.append(x if x.ndim == 1 else x.mean(axis=1))
        prompts = [np.pad(w, (0, max(0, prompt_len - len(w))))[:prompt_len] for w in wavs]
        with torch.no_grad():
            tokens, lens = s3_tokenizer(wavs)
            prompt_tokens, _ = s3_tokenizer(prompts)
            spk = ve.embeds_from_wavs(wavs, sample_rate=S3_SR)
        for i, r in enumerate(batch):
            speech = tokens[i, : int(lens[i])].cpu()
            token_text = text_for_tokenizer(r["text"], punc_norm, fix_dotless_i=args.fix_dotless_i)
            text_tokens = tokenizer.text_to_tokens(token_text, language_id=args.language_token).squeeze(0).long()
            torch.save({"speech_tokens": torch.cat([speech, torch.tensor([stop_token], dtype=speech.dtype)]),
                        "speaker_emb": torch.from_numpy(np.asarray(spk[i], dtype=np.float32)),
                        "prompt_tokens": prompt_tokens[i].cpu(),
                        "text_tokens": text_tokens}, out / f"{r['id']}.pt")
        done += len(batch)
        if (start // args.batch) % 20 == 0 or done == len(pending):
            elapsed = time.time() - started
            print(json.dumps({"done": done, "pending": len(pending), "clips_per_s": round(done / elapsed, 2),
                              "eta_min": round((len(pending) - done) / max(done / elapsed, 1e-6) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
