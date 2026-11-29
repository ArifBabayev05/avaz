"""Acoustic N-best rescoring: let our Whisper models judge which candidate transcript fits the audio.

For every clip, each candidate text (raw ASR hypotheses and LLM-fused variants) is scored by teacher-forced
log P(text | audio) under one or more Whisper checkpoints. The final score is
    sum_model logP + length_bonus * n_tokens
(the bonus offsets the bias towards short outputs; tune it on a dev set). Writes one JSON with per-clip,
per-candidate scores so selection weights can be tuned offline.
Usage: acoustic_rescore.py --audio-glob '/path/*.wav' --model m1 --model m2 --cand name=dump.json ... --out scores.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-glob", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--cand", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "16")))
    import glob  # noqa: PLC0415

    audio = {Path(p).stem: p for p in glob.glob(args.audio_glob)}
    dumps = {c.split("=", 1)[0]: json.loads(Path(c.split("=", 1)[1]).read_text()) for c in args.cand}
    scores: dict = {clip: {name: {"text": d[clip]["text"], "logp": {}, "tokens": 0}
                           for name, d in dumps.items() if clip in d} for clip in audio}
    for model_path in args.model:
        processor = WhisperProcessor.from_pretrained(model_path)
        model = WhisperForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32).eval()
        prefix = processor.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|az|>", "<|transcribe|>", "<|notimestamps|>"])
        eot = processor.tokenizer.eos_token_id
        for clip, path in audio.items():
            samples, rate = sf.read(path, dtype="float32", always_2d=True)
            wave = torch.from_numpy(samples.mean(1))
            if rate != 16000:
                wave = AF.resample(wave, rate, 16000)
            features = processor.feature_extractor(wave.numpy(), sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                encoded = model.model.encoder(features).last_hidden_state
                for name, item in scores[clip].items():
                    ids = processor.tokenizer(" " + item["text"].strip(), add_special_tokens=False).input_ids[:440]
                    tokens = torch.tensor([prefix + ids + [eot]])
                    logits = model(encoder_outputs=(encoded,), decoder_input_ids=tokens[:, :-1]).logits
                    logp = torch.log_softmax(logits, -1).gather(-1, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)
                    item["logp"][model_path] = float(logp[0, len(prefix) - 1:].sum())
                    item["tokens"] = len(ids) + 1
            print(clip, Path(model_path).name, flush=True)
    Path(args.out).write_text(json.dumps(scores, ensure_ascii=False))


if __name__ == "__main__":
    main()
