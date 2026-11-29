from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import load_pcm16_mono, resample_swr
from .public_telephony_training import validate_public_telephony_training_set


@dataclass(frozen=True, slots=True)
class TrainingRuntime:
    device: str
    dtype_name: str
    autocast_device_type: str | None


def resolve_training_runtime(torch_module, requested_device: str) -> TrainingRuntime:
    requested = requested_device.strip().casefold()
    if requested == "auto":
        if torch_module.cuda.is_available():
            requested = "cuda:0"
        elif torch_module.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested.startswith("cuda"):
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if bool(torch_module.cuda.is_bf16_supported()):
            return TrainingRuntime(requested, "bfloat16", "cuda")
        return TrainingRuntime(requested, "float32", None)
    if requested == "mps":
        if not torch_module.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        # Full precision is slower, but avoids unsupported/unstable mixed-precision
        # paths observed across macOS and PyTorch releases.
        return TrainingRuntime("mps", "float32", None)
    if requested == "cpu":
        return TrainingRuntime("cpu", "float32", None)
    raise ValueError("device must be auto, cpu, mps or cuda[:index]")


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def smoke_rows(rows: list[dict], count: int) -> list[dict]:
    if count <= 0:
        raise ValueError("Smoke example count must be positive")
    if count > len(rows):
        raise ValueError(
            f"Smoke example count {count} exceeds available rows {len(rows)}"
        )
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            str(row.get("example_id", "")).encode("utf-8")
        ).hexdigest(),
    )[:count]


def _dtype(torch_module, name: str):
    return {
        "float32": torch_module.float32,
        "bfloat16": torch_module.bfloat16,
    }[name]


def _autocast(torch_module, runtime: TrainingRuntime):
    if runtime.autocast_device_type is None:
        return contextlib.nullcontext()
    return torch_module.autocast(
        device_type=runtime.autocast_device_type,
        dtype=_dtype(torch_module, runtime.dtype_name),
    )


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _save_inference_checkpoint(model, processor, output: Path) -> None:
    """Persist a checkpoint with decoder caching enabled for inference."""
    previous_use_cache = bool(model.config.use_cache)
    model.config.use_cache = True
    try:
        model.save_pretrained(output, safe_serialization=True)
    finally:
        model.config.use_cache = previous_use_cache
    processor.save_pretrained(output)


def configure_model_freezing(
    model,
    *,
    freeze_encoder: bool,
    freeze_decoder: bool,
) -> dict[str, int | bool]:
    """Freeze one side of Whisper without silently leaving its output head trainable."""
    if freeze_encoder and freeze_decoder:
        raise ValueError("freeze_encoder and freeze_decoder are mutually exclusive")
    if freeze_encoder:
        model.freeze_encoder()
    if freeze_decoder:
        for parameter in model.model.decoder.parameters():
            parameter.requires_grad = False
        for parameter in model.proj_out.parameters():
            parameter.requires_grad = False
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    frozen = sum(
        parameter.numel()
        for parameter in model.parameters()
        if not parameter.requires_grad
    )
    if trainable <= 0:
        raise ValueError("Model freezing left no trainable parameters")
    return {
        "freeze_encoder": freeze_encoder,
        "freeze_decoder": freeze_decoder,
        "trainable_parameter_count": trainable,
        "frozen_parameter_count": frozen,
    }


def _train(args, validation: dict, runtime: TrainingRuntime) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    training_root = Path(args.training_set).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        args.processor_model,
        revision=args.processor_revision,
    )
    processor.tokenizer.set_prefix_tokens(language="az", task="transcribe")

    class ManifestDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict:
            row = self.rows[index]
            pcm16, sample_rate = load_pcm16_mono(
                training_root / str(row["audio_file"])
            )
            signal = resample_swr(pcm16, sample_rate, 16000) / 32768.0
            features = processor.feature_extractor(
                np.asarray(signal, dtype=np.float32),
                sampling_rate=16000,
                return_tensors="pt",
            ).input_features[0]
            labels = processor.tokenizer(str(row["text"])).input_ids
            return {"input_features": features, "labels": labels}

    class Collator:
        def __call__(self, rows: list[dict]) -> dict:
            input_features = torch.stack([row["input_features"] for row in rows])
            labels = processor.tokenizer.pad(
                {"input_ids": [row["labels"] for row in rows]},
                return_tensors="pt",
            )
            label_ids = labels.input_ids.masked_fill(
                labels.attention_mask.ne(1), -100
            )
            if (
                label_ids.shape[1]
                and (label_ids[:, 0] == processor.tokenizer.bos_token_id).all()
            ):
                label_ids = label_ids[:, 1:]
            return {"input_features": input_features, "labels": label_ids}

    train_rows = _rows(training_root / "train.jsonl")
    validation_rows = _rows(training_root / "validation.jsonl")
    if args.smoke_run:
        train_rows = smoke_rows(train_rows, args.smoke_train_examples)
        validation_rows = smoke_rows(
            validation_rows, args.smoke_validation_examples
        )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    collator = Collator()
    train_loader = DataLoader(
        ManifestDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        ManifestDataset(validation_rows),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    dtype = _dtype(torch, runtime.dtype_name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        revision=args.model_revision,
        dtype=dtype,
        use_safetensors=True,
    ).to(runtime.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    freezing = configure_model_freezing(
        model,
        freeze_encoder=args.freeze_encoder,
        freeze_decoder=args.freeze_decoder,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation)
    total_updates = updates_per_epoch * args.epochs
    warmup_updates = max(1, round(total_updates * args.warmup_ratio))

    def learning_rate(step: int) -> float:
        if step < warmup_updates:
            return args.learning_rate * (step + 1) / warmup_updates
        progress = (step - warmup_updates) / max(
            1, total_updates - warmup_updates
        )
        return args.learning_rate * max(0.05, 1.0 - progress)

    def validation_loss() -> float:
        model.eval()
        losses: list[float] = []
        with torch.inference_mode():
            for batch in validation_loader:
                features = batch["input_features"].to(
                    device=runtime.device, dtype=dtype
                )
                labels = batch["labels"].to(runtime.device)
                with _autocast(torch, runtime):
                    loss = model(input_features=features, labels=labels).loss
                losses.append(float(loss.detach().cpu()))
        return sum(losses) / len(losses)

    initial_validation_loss = validation_loss()
    print(
        json.dumps(
            {
                "stage": "before_training",
                "validation_loss": round(initial_validation_loss, 6),
            }
        ),
        flush=True,
    )
    history: list[dict] = []
    best_validation_loss = float("inf")
    global_step = 0
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch_index, batch in enumerate(train_loader, start=1):
            features = batch["input_features"].to(
                device=runtime.device, dtype=dtype
            )
            labels = batch["labels"].to(runtime.device)
            with _autocast(torch, runtime):
                loss = model(input_features=features, labels=labels).loss
            (loss / args.gradient_accumulation).backward()
            epoch_losses.append(float(loss.detach().cpu()))
            if (
                batch_index % args.gradient_accumulation == 0
                or batch_index == len(train_loader)
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(global_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                print(
                    f"epoch={epoch}/{args.epochs} update={global_step}/{total_updates} "
                    f"loss={epoch_losses[-1]:.5f}",
                    flush=True,
                )
        held_out_loss = validation_loss()
        epoch_report = {
            "epoch": epoch,
            "training_loss": round(sum(epoch_losses) / len(epoch_losses), 6),
            "validation_loss": round(held_out_loss, 6),
        }
        history.append(epoch_report)
        checkpoint = output / f"checkpoint-epoch-{epoch}"
        _save_inference_checkpoint(model, processor, checkpoint)
        if held_out_loss < best_validation_loss:
            best_validation_loss = held_out_loss
            _save_inference_checkpoint(model, processor, output / "best")
        print(json.dumps(epoch_report), flush=True)

    report = {
        "schema_version": 1,
        "strategy": "public_telephony_whisper_adaptation_v1",
        "training_set": validation,
        "model": args.model,
        "model_revision": args.model_revision,
        "processor_model": args.processor_model,
        "processor_revision": args.processor_revision,
        "runtime": {
            "device": runtime.device,
            "dtype": runtime.dtype_name,
            "autocast_device_type": runtime.autocast_device_type,
        },
        **freezing,
        "smoke_run": args.smoke_run,
        "training_examples_used": len(train_rows),
        "validation_examples_used": len(validation_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "history": history,
        "initial_validation_loss": round(initial_validation_loss, 6),
        "best_validation_loss": round(best_validation_loss, 6),
        "validation_loss_reduction": round(
            initial_validation_loss - best_validation_loss,
            6,
        ),
        "elapsed_sec": round(time.monotonic() - started, 3),
        "gold_used": False,
        "representative_holdout_contamination": False,
        "production_eligible": False,
        "accuracy_claim": None,
        "next_gate": (
            "Freeze the best checkpoint and measure WER/SA-WER/numeric accuracy on the "
            "complete independently adjudicated representative packet."
        ),
    }
    _write_json(output / "training_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper on a validated public telephony adaptation set"
    )
    parser.add_argument("--training-set", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--model", default="valiyevfagan/whisper-small-az")
    parser.add_argument(
        "--model-revision", default="93435a81c05d3df93a512dc1ef0fb6643f3d7f0d"
    )
    parser.add_argument("--processor-model", default="openai/whisper-small")
    parser.add_argument(
        "--processor-revision", default="973afd24965f72e36ca33b3055d56a652f456b4d"
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument(
        "--freeze-decoder",
        action="store_true",
        help=(
            "Train only the acoustic encoder while preserving the decoder and "
            "language projection head"
        ),
    )
    parser.add_argument("--smoke-run", action="store_true")
    parser.add_argument("--smoke-train-examples", type=int, default=8)
    parser.add_argument("--smoke-validation-examples", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        (args.freeze_encoder and args.freeze_decoder)
        or
        args.epochs <= 0
        or args.batch_size <= 0
        or args.gradient_accumulation <= 0
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or not 0.0 <= args.warmup_ratio < 1.0
        or args.max_grad_norm <= 0
        or args.num_workers < 0
        or args.smoke_train_examples <= 0
        or args.smoke_validation_examples <= 0
    ):
        raise ValueError("Invalid training hyperparameters")
    if not args.dry_run and not args.output_dir:
        parser.error("--output-dir is required unless --dry-run is used")

    validation = validate_public_telephony_training_set(args.training_set)
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Training requires the model-conversion dependencies (torch and transformers)"
        ) from error
    runtime = resolve_training_runtime(torch, args.device)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "dry_run_valid",
                    "training_set": validation,
                    "runtime": {
                        "device": runtime.device,
                        "dtype": runtime.dtype_name,
                        "autocast_device_type": runtime.autocast_device_type,
                    },
                    "model_downloaded": False,
                    "training_started": False,
                    "gold_used": False,
                    "representative_holdout_contamination": False,
                    "accuracy_claim": None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    report = _train(args, validation, runtime)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
