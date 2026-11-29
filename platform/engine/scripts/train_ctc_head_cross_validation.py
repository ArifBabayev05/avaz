from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from score_ctc_candidates import (
    _configure_transformers_bridge,
    _ctc_text,
    _read_audio,
)


@dataclass
class Example:
    call_id: str
    source_id: str
    group: str
    reference: list[str]
    hidden: object
    labels: object


def _configuration(value: str) -> tuple[int, float]:
    raw_epochs, separator, raw_rate = value.partition(",")
    if not separator:
        raise argparse.ArgumentTypeError("Expected EPOCHS,LEARNING_RATE")
    epochs = int(raw_epochs)
    learning_rate = float(raw_rate)
    if epochs <= 0 or learning_rate <= 0:
        raise argparse.ArgumentTypeError("Epochs and learning rate must be positive")
    return epochs, learning_rate


def _error_count(reference: list[str], hypothesis: str) -> int:
    from azcall.evaluation import edit_counts, evaluation_words

    edits = edit_counts(reference, evaluation_words(hypothesis))
    return edits.substitutions + edits.deletions + edits.insertions


def _write_prediction(root: Path, example: Example, text: str, model: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "benchmark_type": "ctc_head_source_group_cross_validation",
        "status": "completed",
        "call_id": example.call_id,
        "source_id": example.source_id,
        "provider": "huggingface_local",
        "model": model,
        "text": text,
        "transcript": {"language": "aze", "text": text, "segments": []},
        "evaluation_capabilities": {
            "source": "source_group_held_out_ctc_head",
            "text": True,
            "segment_roles": False,
            "time_alignment": False,
            "diarization": False,
        },
        "summary": {"status": "completed", "word_count": len(text.split())},
    }
    (root / f"{example.call_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Source-group CV for a frozen Wav2Vec2 encoder and trainable CTC head"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--head-device",
        help=(
            "Device for the small trainable CTC head. Defaults to --device; use "
            "CPU when the feature device does not implement CTC loss."
        ),
    )
    parser.add_argument("--transformers-site")
    parser.add_argument("--compatibility-site")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--configuration",
        action="append",
        type=_configuration,
        default=[],
        help="Repeatable EPOCHS,LEARNING_RATE pair",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    configurations = args.configuration or [(1, 1e-4), (3, 1e-4), (3, 5e-4)]

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from scipy.signal import resample_poly

    _configure_transformers_bridge(
        torch=torch,
        transformers_site=(
            Path(args.transformers_site).resolve()
            if args.transformers_site
            else None
        ),
        compatibility_site=(
            Path(args.compatibility_site).resolve()
            if args.compatibility_site
            else None
        ),
    )
    import transformers

    if args.transformers_site:
        transformers.utils.import_utils._sklearn_available = False
        transformers.utils.import_utils._librosa_available = False
        transformers.utils.import_utils._torchvision_available = False
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    from azcall.evaluation import gold_tokens
    from azcall.stt_benchmark import file_source_id

    packet = Path(args.packet).resolve()
    model_dir = Path(args.model_dir).resolve()
    adapter = (
        Path(args.adapter).resolve() if args.adapter else model_dir / "adapter.az.pt"
    )
    output = Path(args.output_dir).resolve()
    head_device = args.head_device or args.device
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]

    processor = Wav2Vec2Processor.from_pretrained(model_dir, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True)
    if adapter.is_file():
        model.load_state_dict(
            torch.load(adapter, map_location="cpu", weights_only=True), strict=False
        )
    feature_dtype = (
        torch.float16 if args.device.startswith("cuda") else torch.float32
    )
    model.to(device=args.device, dtype=feature_dtype).eval()
    hidden_size = int(model.config.hidden_size)
    base_head = {
        key: value.detach().float().cpu().clone()
        for key, value in model.lm_head.state_dict().items()
    }

    run_started = time.time()
    examples = []
    feature_started = time.time()
    # The frozen encoder needs no gradients, but the cached hidden states are
    # later inputs to a trainable head. ``inference_mode`` would mark them as
    # inference tensors and make autograd reject that downstream use.
    with torch.no_grad():
        for index, task in enumerate(tasks, start=1):
            call_id = str(task["call_id"])
            audio_path = packet / str(task["audio_file"])
            observed_source_id = file_source_id(audio_path)
            if observed_source_id != str(task["source_id"]):
                raise ValueError(f"{call_id} source_id does not match audio content")
            audio = _read_audio(
                audio_path, np, resample_poly
            )
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            model_inputs = {
                "input_values": inputs.input_values.to(
                    args.device, dtype=feature_dtype
                )
            }
            if "attention_mask" in inputs:
                model_inputs["attention_mask"] = inputs.attention_mask.to(args.device)
            hidden = model.wav2vec2(**model_inputs).last_hidden_state.cpu()
            gold = json.loads(
                (gold_root / f"{call_id}.json").read_text(encoding="utf-8")
            )
            reference = gold_tokens(gold)
            target_text = _ctc_text(" ".join(reference))
            labels = torch.tensor(
                processor.tokenizer(
                    target_text, add_special_tokens=False
                ).input_ids,
                dtype=torch.long,
            )
            examples.append(
                Example(
                    call_id=call_id,
                    source_id=str(task["source_id"]),
                    group=str(
                        task.get("clip_provenance", {}).get("original_source_id")
                        or task["source_id"]
                    ),
                    reference=reference,
                    hidden=hidden,
                    labels=labels,
                )
            )
            print(f"features [{index}/{len(tasks)}] {call_id}", flush=True)
    feature_elapsed = time.time() - feature_started

    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif args.device == "mps":
        torch.mps.empty_cache()
    blank = processor.tokenizer.pad_token_id
    reference_words = sum(len(example.reference) for example in examples)
    groups = sorted({example.group for example in examples})

    def new_head():
        head = torch.nn.Linear(hidden_size, len(processor.tokenizer)).to(head_device)
        head.load_state_dict(base_head)
        return head

    def decode(head, example: Example) -> str:
        head.eval()
        with torch.inference_mode():
            logits = head(example.hidden.to(head_device, dtype=torch.float32))
        prediction = torch.argmax(logits, dim=-1)
        return processor.batch_decode(prediction.cpu())[0].strip()

    baseline_head = new_head()
    baseline_errors = 0
    for example in examples:
        text = decode(baseline_head, example)
        baseline_errors += _error_count(example.reference, text)
        _write_prediction(
            output / "baseline", example, text, f"local/{model_dir.name}-base-head"
        )
    del baseline_head

    rows = []
    for epochs, learning_rate in configurations:
        label = f"epochs-{epochs}-lr-{learning_rate:g}"
        total_errors = 0
        fold_rows = []
        for fold_index, heldout_group in enumerate(groups, start=1):
            head = new_head()
            head.train()
            optimizer = torch.optim.AdamW(
                head.parameters(),
                lr=learning_rate,
                weight_decay=args.weight_decay,
            )
            training = [
                example for example in examples if example.group != heldout_group
            ]
            for epoch in range(epochs):
                ordered = list(training)
                random.Random(1000 * fold_index + epoch).shuffle(ordered)
                for example in ordered:
                    logits = head(
                        example.hidden.to(head_device, dtype=torch.float32)
                    )
                    log_probabilities = logits.log_softmax(dim=-1).transpose(0, 1)
                    input_lengths = torch.tensor(
                        [logits.shape[1]], device=head_device
                    )
                    targets = example.labels.to(head_device)
                    target_lengths = torch.tensor(
                        [len(targets)], device=head_device
                    )
                    loss = functional.ctc_loss(
                        log_probabilities,
                        targets,
                        input_lengths,
                        target_lengths,
                        blank=blank,
                        reduction="mean",
                        zero_infinity=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    optimizer.step()

            fold_errors = 0
            heldout = [
                example for example in examples if example.group == heldout_group
            ]
            for example in heldout:
                text = decode(head, example)
                errors = _error_count(example.reference, text)
                fold_errors += errors
                _write_prediction(
                    output / label,
                    example,
                    text,
                    f"local/{model_dir.name}-head-cv-{label}",
                )
            total_errors += fold_errors
            fold_rows.append(
                {
                    "group": heldout_group,
                    "call_ids": [example.call_id for example in heldout],
                    "errors": fold_errors,
                }
            )
            del head, optimizer
        rows.append(
            {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "errors": total_errors,
                "micro_word_accuracy": round(
                    1 - total_errors / reference_words, 6
                ),
                "folds": fold_rows,
            }
        )
        print(f"{label}: {total_errors} errors", flush=True)

    report = {
        "schema_version": 1,
        "benchmark_type": "frozen_encoder_ctc_head_source_group_cv",
        "model": model_dir.name,
        "adapter": adapter.name if adapter.is_file() else None,
        "reference_words": reference_words,
        "group_count": len(groups),
        "feature_device": args.device,
        "head_device": head_device,
        "feature_dtype": str(feature_dtype),
        "hidden_size": hidden_size,
        "source_id_verified": True,
        "feature_extraction_sec": round(feature_elapsed, 3),
        "elapsed_sec": round(time.time() - run_started, 3),
        "baseline": {
            "errors": baseline_errors,
            "micro_word_accuracy": round(1 - baseline_errors / reference_words, 6),
        },
        "configurations": rows,
        "selection_note": (
            "Configurations are fixed diagnostics. Selecting the best row from this "
            "report is not nested cross-validation and is not a production estimate."
        ),
        "production_eligible": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
