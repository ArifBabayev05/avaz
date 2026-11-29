from __future__ import annotations

import argparse
import gc
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from azcall.audio import AudioInspector, load_pcm16_mono, resample_swr
from azcall.owner_gold import normalize_owner_gold
from azcall.public_telephony_train_cli import configure_model_freezing
from train_whisper_weak_telephony import Collator, Example, TelephonyDataset


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _training_examples(
    packet: Path, calls: list[dict], *, gold_root: Path
) -> list[Example]:
    rows: list[Example] = []
    for call in calls:
        call_id = str(call["call_id"])
        audio = (packet / call["audio_file"]).resolve()
        duration = float(
            call.get("audio_duration_sec")
            or AudioInspector().inspect(audio).duration_sec
        )
        raw_gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        gold, _audit = normalize_owner_gold(
            raw_gold, allow_revealed_for_training=True
        )
        usable = [
            segment
            for segment in gold.get("segments", [])
            if str(segment.get("role", "")) != "system"
            and not bool(segment.get("unintelligible"))
            and str(segment.get("text", "")).strip() not in {"", "-"}
        ]
        full_text = " ".join(str(segment["text"]).strip() for segment in usable)
        if full_text:
            rows.append(Example(str(audio), call_id, 0.0, duration, full_text))
        for segment in usable:
            if bool(segment.get("overlap")):
                continue
            start = max(0.0, float(segment["start"]) - 0.15)
            end = min(duration, float(segment["end"]) + 0.15)
            if end - start < 0.45:
                continue
            rows.append(
                Example(
                    str(audio),
                    call_id,
                    start,
                    end,
                    str(segment["text"]).strip(),
                )
            )
    return rows


def _train_fold(
    *,
    model_name: str,
    processor,
    examples: list[Example],
    epochs: int,
    batch_size: int,
    accumulation: int,
    learning_rate: float,
    device: str,
    seed: int,
    freeze_encoder: bool,
    freeze_decoder: bool,
) -> tuple[object, dict]:
    random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(
        TelephonyDataset(examples, processor),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=Collator(processor),
    )
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name,
        dtype=dtype,
        use_safetensors=True,
    ).to(device)
    model.config.use_cache = False
    freezing = configure_model_freezing(
        model,
        freeze_encoder=freeze_encoder,
        freeze_decoder=freeze_decoder,
    )
    if not device.startswith("mps"):
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=0.01,
    )
    optimizer.zero_grad(set_to_none=True)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch_index, batch in enumerate(loader, start=1):
            features = batch["input_features"].to(device=device, dtype=dtype)
            labels = batch["labels"].to(device)
            autocast = (
                torch.autocast(device_type="cuda", dtype=dtype)
                if device.startswith("cuda")
                else nullcontext()
            )
            with autocast:
                loss = model(input_features=features, labels=labels).loss
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
            if batch_index % accumulation == 0 or batch_index == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        history.append(
            {"epoch": epoch, "training_loss": round(sum(losses) / len(losses), 6)}
        )
        print(
            f"epoch={epoch}/{epochs} training_loss={history[-1]['training_loss']}",
            flush=True,
        )
    model.eval()
    return model, {
        "example_count": len(examples),
        "history": history,
        **freezing,
    }


def _decode(*, model, processor, audio_path: Path, device: str) -> tuple[str, float]:
    pcm16, source_rate = load_pcm16_mono(audio_path)
    audio = resample_swr(pcm16.astype(np.float32), source_rate, 16000) / 32768.0
    inputs = processor(
        np.asarray(audio, dtype=np.float32),
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
    )
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    features = inputs.input_features.to(device=device, dtype=dtype)
    attention_mask = inputs.attention_mask.to(device)
    started = time.time()
    with torch.inference_mode():
        generated = model.generate(
            features,
            attention_mask=attention_mask,
            language="az",
            task="transcribe",
            max_new_tokens=256,
            do_sample=False,
        )
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return text, time.time() - started


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Source-group cross-validation for Gold-adapted Whisper"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument(
        "--gold-dir",
        help="Optional explicit Gold directory for provisional source-CV diagnostics",
    )
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument(
        "--held-out-group",
        action="append",
        default=[],
        help="Limit the diagnostic to this original source group (repeatable)",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="valiyevfagan/whisper-small-az")
    parser.add_argument("--processor-model", default="openai/whisper-small")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument(
        "--freeze-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the text decoder only (default: enabled)",
    )
    parser.add_argument(
        "--freeze-decoder",
        action="store_true",
        help="Train only the acoustic encoder and preserve the language side",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260821)
    args = parser.parse_args()
    if args.freeze_encoder and args.freeze_decoder:
        raise ValueError("freeze_encoder and freeze_decoder are mutually exclusive")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.device.startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = list(manifest.get("calls", []))
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    gold_root = (
        Path(args.gold_dir).resolve()
        if args.gold_dir
        else packet / "gold" / "owner-reviewed" / "reviewer-a"
    )
    groups = sorted(
        {
            str(call.get("clip_provenance", {}).get("original_source_id"))
            for call in calls
        }
    )
    if not groups or "" in groups:
        raise ValueError("Every call needs an original source group")
    if args.held_out_group:
        requested_groups = set(args.held_out_group)
        unknown_groups = sorted(requested_groups - set(groups))
        if unknown_groups:
            raise ValueError(f"Unknown held-out source groups: {unknown_groups}")
        groups = [group for group in groups if group in requested_groups]
    processor = AutoProcessor.from_pretrained(args.processor_model)
    processor.tokenizer.set_prefix_tokens(language="az", task="transcribe")
    folds = []
    started = time.time()
    for fold_index, held_out_group in enumerate(groups, start=1):
        train_calls = [
            call
            for call in calls
            if str(call["clip_provenance"]["original_source_id"]) != held_out_group
        ]
        test_calls = [
            call
            for call in calls
            if str(call["clip_provenance"]["original_source_id"]) == held_out_group
        ]
        examples = _training_examples(packet, train_calls, gold_root=gold_root)
        model, training = _train_fold(
            model_name=args.model,
            processor=processor,
            examples=examples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            accumulation=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            device=args.device,
            seed=args.seed + fold_index,
            freeze_encoder=args.freeze_encoder,
            freeze_decoder=args.freeze_decoder,
        )
        decoded = []
        for call in test_calls:
            call_id = str(call["call_id"])
            audio_path = (packet / call["audio_file"]).resolve()
            text, elapsed = _decode(
                model=model,
                processor=processor,
                audio_path=audio_path,
                device=args.device,
            )
            row = {
                "schema_version": 1,
                "benchmark_type": "source_group_cross_validated_whisper",
                "call_id": call_id,
                "source_id": str(call["source_id"]),
                "provider": "local_gold_cv_diagnostic",
                "model": f"{args.model}+gold-source-cv",
                "held_out_original_source_id": held_out_group,
                "audio_duration_sec": float(call["audio_duration_sec"]),
                "elapsed_sec": round(elapsed, 3),
                "text": text,
                "word_count": len(text.split()),
                "transcript": {"language": "aze", "text": text, "segments": []},
                "accuracy_status": "source_group_cross_validated_diagnostic",
            }
            _write(output / f"{call_id}.json", row)
            decoded.append(call_id)
        folds.append(
            {
                "held_out_original_source_id": held_out_group,
                "train_call_count": len(train_calls),
                "test_call_ids": decoded,
                **training,
            }
        )
        print(
            f"fold={fold_index}/{len(groups)} held_out={held_out_group} "
            f"train_examples={training['example_count']} test_calls={len(decoded)}",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    report = {
        "schema_version": 1,
        "strategy": "leave_one_original_source_out_whisper_adaptation_v1",
        "base_model": args.model,
        "processor_model": args.processor_model,
        "group_count": len(groups),
        "call_count": len(calls),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "freeze_encoder": args.freeze_encoder,
        "freeze_decoder": args.freeze_decoder,
        "folds": folds,
        "elapsed_sec": round(time.time() - started, 3),
        "gold_leakage_policy": "Held-out original source audio and Gold are excluded from each fold's training.",
        "revealed_candidate_policy": "Revealed calls may be training examples, but must remain excluded from blind evaluation metrics.",
        "production_eligible": False,
    }
    _write(output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
