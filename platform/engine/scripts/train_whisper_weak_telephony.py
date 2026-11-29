from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from azcall.audio import AudioInspector, load_pcm16_mono, resample_swr


_LINE = re.compile(
    r"^\[(\d{2}:\d{2}(?:\.\d+)?)\s*-\s*(\d{2}:\d{2}(?:\.\d+)?)\]"
    r"\s*\|\s*([^|]+?)\s*:\s*\|\s*(.*?)\s*\|\s*$"
)


def _seconds(value: str) -> float:
    minutes, seconds = value.split(":", 1)
    return int(minutes) * 60 + float(seconds)


@dataclass(frozen=True)
class Example:
    audio_path: str
    source_stem: str
    start: float
    end: float
    text: str


def _examples(
    transcript_dir: Path,
    *,
    excluded_stems: set[str],
    minimum_duration: float,
    minimum_words: int,
    padding_sec: float,
) -> list[Example]:
    rows: list[Example] = []
    for transcript in sorted(transcript_dir.resolve().glob("*.txt")):
        if transcript.stem in excluded_stems:
            continue
        audio = transcript.with_suffix(".wav")
        if not audio.is_file():
            raise FileNotFoundError(audio)
        duration = AudioInspector().inspect(audio).duration_sec
        for raw in transcript.read_text(encoding="utf-8").splitlines():
            match = _LINE.match(raw.strip())
            if match is None:
                continue
            role = match.group(3).strip().casefold()
            if role not in {"agent", "customer", "operator", "müştəri"}:
                continue
            text = " ".join(match.group(4).strip().split())
            start = max(0.0, _seconds(match.group(1)) - padding_sec)
            end = min(duration, _seconds(match.group(2)) + padding_sec)
            if end - start < minimum_duration or len(text.split()) < minimum_words:
                continue
            if end - start > 30.0:
                continue
            rows.append(Example(str(audio), transcript.stem, start, end, text))
    return rows


class TelephonyDataset(Dataset):
    def __init__(self, examples: list[Example], processor, sample_rate: int = 16000):
        self.examples = examples
        self.processor = processor
        self.sample_rate = sample_rate
        self._audio: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.examples)

    def _load(self, path: str) -> np.ndarray:
        if path not in self._audio:
            pcm16, source_rate = load_pcm16_mono(path)
            audio = resample_swr(
                pcm16.astype(np.float32), source_rate, self.sample_rate
            ) / 32768.0
            self._audio[path] = np.asarray(audio, dtype=np.float32)
        return self._audio[path]

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        audio = self._load(example.audio_path)
        start = int(round(example.start * self.sample_rate))
        end = int(round(example.end * self.sample_rate))
        features = self.processor.feature_extractor(
            audio[start:end],
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        ).input_features[0]
        labels = self.processor.tokenizer(example.text).input_ids
        return {"input_features": features, "labels": labels}


class Collator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows: list[dict]) -> dict:
        input_features = torch.stack([row["input_features"] for row in rows])
        labels = self.processor.tokenizer.pad(
            {"input_ids": [row["labels"] for row in rows]},
            return_tensors="pt",
        )
        label_ids = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if (label_ids[:, 0] == self.processor.tokenizer.bos_token_id).all():
            label_ids = label_ids[:, 1:]
        return {"input_features": input_features, "labels": label_ids}


def _mean_loss(model, loader, device: str, dtype: torch.dtype) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["input_features"].to(device=device, dtype=dtype)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type="cuda", dtype=dtype):
                losses.append(float(model(input_features=features, labels=labels).loss))
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapt Whisper on independent weak timestamped telephony labels"
    )
    parser.add_argument("--transcript-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="valiyevfagan/whisper-small-az")
    parser.add_argument("--processor-model", default="openai/whisper-small")
    parser.add_argument("--exclude-stem", action="append", default=[])
    parser.add_argument("--validation-stem", action="append", default=[])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--minimum-duration", type=float, default=0.7)
    parser.add_argument("--minimum-words", type=int, default=2)
    parser.add_argument("--padding-sec", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.gradient_accumulation <= 0:
        raise ValueError("Epoch, batch and accumulation values must be positive")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but is unavailable")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.processor_model)
    processor.tokenizer.set_prefix_tokens(language="az", task="transcribe")
    examples = _examples(
        Path(args.transcript_dir),
        excluded_stems=set(args.exclude_stem),
        minimum_duration=args.minimum_duration,
        minimum_words=args.minimum_words,
        padding_sec=args.padding_sec,
    )
    validation_stems = set(args.validation_stem)
    train_examples = [row for row in examples if row.source_stem not in validation_stems]
    validation_examples = [row for row in examples if row.source_stem in validation_stems]
    if not train_examples or not validation_examples:
        raise ValueError("Both training and validation examples are required")
    random.shuffle(train_examples)

    collator = Collator(processor)
    train_loader = DataLoader(
        TelephonyDataset(train_examples, processor),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        TelephonyDataset(validation_examples, processor),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    dtype = torch.bfloat16
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        dtype=dtype,
        use_safetensors=True,
    ).to(args.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    update_count = math.ceil(len(train_loader) / args.gradient_accumulation)
    total_updates = update_count * args.epochs
    warmup_updates = max(1, round(total_updates * 0.08))

    def learning_rate(step: int) -> float:
        if step < warmup_updates:
            return args.learning_rate * (step + 1) / warmup_updates
        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return args.learning_rate * max(0.05, 1 - progress)

    started = time.time()
    history = []
    global_step = 0
    best_loss = float("inf")
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for batch_index, batch in enumerate(train_loader, start=1):
            features = batch["input_features"].to(device=args.device, dtype=dtype)
            labels = batch["labels"].to(args.device)
            with torch.autocast(device_type="cuda", dtype=dtype):
                loss = model(input_features=features, labels=labels).loss
                scaled_loss = loss / args.gradient_accumulation
            scaled_loss.backward()
            epoch_losses.append(float(loss.detach()))
            if (
                batch_index % args.gradient_accumulation == 0
                or batch_index == len(train_loader)
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(global_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                print(
                    f"epoch={epoch}/{args.epochs} update={global_step}/{total_updates} "
                    f"loss={float(loss):.4f}",
                    flush=True,
                )
        validation_loss = _mean_loss(model, validation_loader, args.device, dtype)
        row = {
            "epoch": epoch,
            "training_loss": round(sum(epoch_losses) / len(epoch_losses), 6),
            "validation_loss": round(validation_loss, 6),
        }
        history.append(row)
        checkpoint = output / f"checkpoint-epoch-{epoch}"
        model.save_pretrained(checkpoint, safe_serialization=True)
        processor.save_pretrained(checkpoint)
        if validation_loss < best_loss:
            best_loss = validation_loss
            model.save_pretrained(output / "best", safe_serialization=True)
            processor.save_pretrained(output / "best")
        print(json.dumps(row), flush=True)

    report = {
        "schema_version": 1,
        "strategy": "independent_weak_telephony_adaptation_v1",
        "base_model": args.model,
        "processor_model": args.processor_model,
        "excluded_stems": sorted(set(args.exclude_stem)),
        "validation_stems": sorted(validation_stems),
        "training_example_count": len(train_examples),
        "validation_example_count": len(validation_examples),
        "training_source_count": len({row.source_stem for row in train_examples}),
        "validation_source_count": len({row.source_stem for row in validation_examples}),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "history": history,
        "best_validation_loss": round(best_loss, 6),
        "elapsed_sec": round(time.time() - started, 3),
        "gold_used_for_training": False,
        "weak_label_warning": "AI draft transcripts are not owner Gold.",
    }
    (output / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
