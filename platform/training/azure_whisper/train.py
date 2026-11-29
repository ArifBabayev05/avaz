"""Fine-tune Whisper large-v3 for Azerbaijani call-center speech on an Azure GPU.

Input is one or more JSONL manifests with rows:
    {"audio": "<path>", "text": "...", "source": "<dataset>", "split": "train|validation",
     "start": <sec, optional>, "end": <sec, optional>}

Each source gets a sampling weight so scarce telephony data is not drowned out by
read speech. Every training example is passed through a random telephony channel
(8 kHz band limit, mu-law / GSM-like codec, line noise, level changes) so the model
learns the PBX conditions it will meet in production.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    # FLEURS az has a stray combining dot above after "i" in ~10% of rows.
    text = text.replace("i̇", "i").replace("̇", "")
    return " ".join(text.split())


@dataclass
class Row:
    audio: str
    text: str
    source: str
    start: float | None
    end: float | None


def read_manifests(paths: list[str], split: str, audio_root: str = "") -> list[Row]:
    rows: list[Row] = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("split", "train") != split:
                continue
            text = normalize_text(item.get("text", ""))
            if not text:
                continue
            start, end = item.get("start"), item.get("end")
            if start is not None and end is not None and float(end) - float(start) > MAX_SECONDS:
                continue
            audio = item["audio"]
            if not os.path.isabs(audio):
                # Manifests store "<source>/audio/..." relative to the folder holding <source>/.
                audio = os.path.join(audio_root or str(Path(path).resolve().parent.parent), audio)
            rows.append(Row(audio, text, item.get("source", "unknown"), start, end))
    return rows


def load_audio(row: Row) -> np.ndarray:
    info = sf.info(row.audio)
    if row.start is not None and row.end is not None:
        first = int(float(row.start) * info.samplerate)
        frames = int((float(row.end) - float(row.start)) * info.samplerate)
        samples, rate = sf.read(row.audio, start=first, frames=frames, dtype="float32", always_2d=True)
    else:
        samples, rate = sf.read(row.audio, dtype="float32", always_2d=True)
    signal = torch.from_numpy(samples.mean(axis=1))
    if rate != SAMPLE_RATE:
        signal = AF.resample(signal, rate, SAMPLE_RATE)
    return signal[: int(MAX_SECONDS * SAMPLE_RATE)].numpy()


def telephony_channel(signal: np.ndarray, rng: random.Random) -> np.ndarray:
    audio = torch.from_numpy(signal.astype(np.float32))
    if rng.random() < 0.85:
        # Narrowband phone line: 8 kHz, roughly 300-3400 Hz.
        audio = AF.resample(audio, SAMPLE_RATE, 8000)
        audio = AF.highpass_biquad(audio, 8000, rng.uniform(200, 350))
        audio = AF.lowpass_biquad(audio, 8000, rng.uniform(3000, 3700))
        codec = rng.random()
        if codec < 0.5:
            audio = AF.mu_law_decoding(AF.mu_law_encoding(audio.clamp(-1, 1), 256), 256)
        elif codec < 0.75:
            # Coarse requantisation approximates low-bitrate GSM/AMR artefacts.
            levels = rng.choice([32, 64, 128])
            audio = torch.round(audio.clamp(-1, 1) * levels) / levels
        audio = AF.resample(audio, 8000, SAMPLE_RATE)
    if rng.random() < 0.6:
        rms = float(audio.pow(2).mean().sqrt()) + 1e-6
        snr_db = rng.uniform(8, 30)
        noise = torch.randn_like(audio) * rms / (10 ** (snr_db / 20))
        audio = audio + noise
    gain = 10 ** (rng.uniform(-12, 6) / 20)
    audio = (audio * gain).clamp(-1, 1)
    return audio.numpy()


class SpeechDataset(Dataset):
    def __init__(self, rows: list[Row], processor: WhisperProcessor, augment: bool, seed: int):
        self.rows = rows
        self.processor = processor
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        try:
            signal = load_audio(row)
        except Exception:
            return self[(index + 1) % len(self.rows)]
        if self.augment and row.source not in {"cillegio-calls-human-140h", "cillegio-calls-190h"}:
            rng = random.Random(hash((self.seed, index, torch.initial_seed())))
            signal = telephony_channel(signal, rng)
        features = self.processor.feature_extractor(
            signal, sampling_rate=SAMPLE_RATE
        ).input_features[0]
        labels = self.processor.tokenizer(row.text).input_ids
        return {"input_features": features, "labels": labels[:440]}


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict:
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt"
        )
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--audio-root", default="", help="Base dir for relative audio paths")
    parser.add_argument("--source-weight", action="append", default=[],
                        help="source=weight; relative sampling weight per source")
    parser.add_argument("--model", default="openai/whisper-large-v3")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--max-eval-rows", type=int, default=800)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the newest checkpoint-* in --output-dir (after a VM stop)")
    parser.add_argument("--lora-rank", type=int, default=0,
                        help="Train LoRA adapters of this rank instead of all weights (fits 16 GB Macs)")
    args = parser.parse_args()
    use_bf16 = torch.cuda.is_available()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor = WhisperProcessor.from_pretrained(args.model, language="azerbaijani", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32)
    model.generation_config.language = "azerbaijani"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    if args.lora_rank:
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415

        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        ))
        model.print_trainable_parameters()

    train_rows = read_manifests(args.manifest, "train", args.audio_root)
    eval_rows = read_manifests(args.manifest, "validation", args.audio_root)
    random.Random(args.seed).shuffle(eval_rows)
    eval_rows = eval_rows[: args.max_eval_rows]

    weights = {key: float(value) for key, value in (item.split("=", 1) for item in args.source_weight)}
    counts: dict[str, int] = {}
    for row in train_rows:
        counts[row.source] = counts.get(row.source, 0) + 1
    # Each source gets its configured share of samples regardless of its size.
    per_row = [weights.get(row.source, 1.0) / counts[row.source] for row in train_rows]
    print(json.dumps({"train_rows": counts, "eval_rows": len(eval_rows), "weights": weights}, indent=2), flush=True)

    train_set = SpeechDataset(train_rows, processor, augment=True, seed=args.seed)
    eval_set = SpeechDataset(eval_rows, processor, augment=False, seed=args.seed)
    sampler = WeightedRandomSampler(per_row, num_samples=args.steps * args.batch_size * args.gradient_accumulation, replacement=True)

    class WeightedTrainer(Seq2SeqTrainer):
        def _get_train_sampler(self, *unused, **kwargs):
            return sampler

    import evaluate  # noqa: PLC0415

    wer_metric = evaluate.load("wer")

    def compute_metrics(prediction):
        ids = prediction.predictions
        labels = np.where(prediction.label_ids != -100, prediction.label_ids, processor.tokenizer.pad_token_id)
        hyp = [normalize_text(t).lower() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        ref = [normalize_text(t).lower() for t in processor.batch_decode(labels, skip_special_tokens=True)]
        return {"wer": wer_metric.compute(predictions=hyp, references=ref)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.steps,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=args.eval_every,
        save_steps=args.eval_every,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=50,
        dataloader_num_workers=args.workers,
        report_to=os.environ.get("AZCALL_REPORT_TO", "tensorboard").split(","),
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=eval_set,
        data_collator=Collator(processor, processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )
    resume_from = None
    if args.resume:
        checkpoints = sorted(Path(args.output_dir).glob("checkpoint-*"),
                             key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
        resume_from = str(checkpoints[-1]) if checkpoints else None
        print(json.dumps({"resume_from": resume_from}), flush=True)
    trainer.train(resume_from_checkpoint=resume_from)
    final = Path(args.output_dir) / "final"
    if args.lora_rank:
        trainer.model = trainer.model.merge_and_unload()
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    print(json.dumps({"saved": str(final), "best": trainer.state.best_metric}), flush=True)


if __name__ == "__main__":
    main()
