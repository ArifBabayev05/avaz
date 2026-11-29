"""Transcribe a Gold review packet with a Hugging Face Whisper checkpoint.

Writes one prediction JSON per call (same schema as the provider adapters) so the result
can be scored with:  azcall-review-eval <packet> --owner-reviewer reviewer-a \
    --model "<label>" --prediction-set "<label>=<output-dir>"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.azure_openai_stt import normalize_response  # noqa: E402
from azcall.stt_benchmark import packet_audio  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--processor", help="Defaults to --model")
    parser.add_argument("--packet", default=str(ROOT / "work/gold-review-targeted-v05-private"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--beams", type=int, default=5)
    args = parser.parse_args()

    dtype = torch.float16 if args.device in {"mps", "cuda"} else torch.float32
    processor = WhisperProcessor.from_pretrained(args.processor or args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for task in packet_audio(args.packet):
        target = out / f"{task['call_id']}.json"
        if target.is_file():
            continue
        samples, rate = sf.read(task["audio_path"], dtype="float32", always_2d=True)
        audio = torch.from_numpy(samples.mean(axis=1))
        if rate != 16000:
            audio = AF.resample(audio, rate, 16000)
        started = time.monotonic()
        features = processor.feature_extractor(audio.numpy(), sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(features.to(args.device, dtype), language="az", task="transcribe",
                                 num_beams=args.beams, max_new_tokens=220)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        result = normalize_response(response={"text": text}, audio_path=task["audio_path"],
                                    elapsed_sec=time.monotonic() - started, deployment=args.model)
        result["provider"] = "huggingface-whisper"
        result["source_id"] = task["source_id"]
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(task["call_id"], text[:90], flush=True)


if __name__ == "__main__":
    main()
