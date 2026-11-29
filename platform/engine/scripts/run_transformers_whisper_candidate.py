from __future__ import annotations

"""Run a Transformers Whisper model on selected Gold packet clips."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact_identity(source: str, revision: str | None) -> dict:
    path = Path(source).expanduser()
    if not path.exists():
        identity = {"kind": "remote", "source": source, "revision": revision}
        return {**identity, "fingerprint_sha256": _canonical_digest(identity)}
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"Local model/processor source must be a directory: {path}")
    allowed_suffixes = {".json", ".model", ".safetensors", ".txt"}
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and (
            candidate.suffix.casefold() in allowed_suffixes
            or candidate.name in {"tokenizer", "merges", "vocab"}
        )
    )
    if not files:
        raise ValueError(f"Local model/processor directory has no fingerprint files: {path}")
    digest = hashlib.sha256()
    for candidate in files:
        relative = candidate.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with candidate.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return {
        "kind": "local",
        "source": str(path),
        "revision": None,
        "file_count": len(files),
        "fingerprint_sha256": digest.hexdigest(),
    }


def _runtime(torch_module: Any, device: str, dtype_name: str) -> tuple[str, str, Any]:
    resolved_device = device.casefold()
    if resolved_device == "auto":
        if torch_module.cuda.is_available():
            resolved_device = "cuda:0"
        elif torch_module.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    if resolved_device.startswith("cuda") and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if resolved_device == "mps" and not torch_module.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if resolved_device != "cpu" and resolved_device != "mps" and not resolved_device.startswith(
        "cuda"
    ):
        raise ValueError("device must be auto, cpu, mps or cuda[:index]")

    resolved_dtype = dtype_name.casefold()
    if resolved_dtype == "auto":
        if resolved_device.startswith("cuda") and torch_module.cuda.is_bf16_supported():
            resolved_dtype = "bfloat16"
        else:
            resolved_dtype = "float32"
    if resolved_dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError("dtype must be auto, float16, bfloat16 or float32")
    if resolved_device == "cpu" and resolved_dtype != "float32":
        raise ValueError("CPU inference requires float32")
    if resolved_device == "mps" and resolved_dtype == "bfloat16":
        raise ValueError("MPS inference does not support bfloat16 reliably")
    return resolved_device, resolved_dtype, getattr(torch_module, resolved_dtype)


def _load_cached_result(
    path: Path, *, task: dict, configuration_digest: str
) -> dict | None:
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if (
        cached.get("source_id") != task["source_id"]
        or cached.get("configuration_digest") != configuration_digest
        or not str(cached.get("text", "")).strip()
    ):
        return None
    return cached


def _prompt_text(prompt_text: str | None, prompt_file: str | None) -> tuple[str, dict]:
    if prompt_text and prompt_file:
        raise ValueError("Use either prompt-text or prompt-file, not both")
    raw = prompt_text or ""
    source = "inline" if prompt_text else None
    if prompt_file:
        path = Path(prompt_file).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_text(encoding="utf-8")
        source = str(path)
    normalized = " ".join(raw.strip().split())
    if len(normalized) > 2000:
        raise ValueError("Whisper prompt cannot exceed 2000 characters")
    return normalized, {
        "enabled": bool(normalized),
        "source": source,
        "sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "character_count": len(normalized),
        "word_count": len(normalized.split()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument(
        "--processor-model",
        help="Processor/tokenizer source when a fine-tune repository omits tokenizer files",
    )
    parser.add_argument("--processor-revision")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--language",
        default="az",
        help="Whisper language code, or 'auto' to use the model generation config",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--prompt-text")
    parser.add_argument("--prompt-file")
    parser.add_argument(
        "--license-status",
        default="unverified",
        help="License identifier recorded in the audit artifacts",
    )
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")

    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from azcall.audio import load_pcm16_mono, resample_swr

    packet = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    selected = set(args.calls or [])
    tasks = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if selected and call_id not in selected:
            continue
        audio = (packet / raw["audio_file"]).resolve()
        observed_source_id = _source_id(audio)
        declared_source_id = str(raw.get("source_id") or observed_source_id)
        if declared_source_id != observed_source_id:
            raise ValueError(f"Packet source_id mismatch for {call_id}")
        tasks.append(
            {
                "call_id": call_id,
                "source_id": declared_source_id,
                "audio": audio,
                "duration": float(raw.get("audio_duration_sec") or 0.0),
            }
        )
    if selected:
        missing = sorted(selected - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    if not tasks:
        raise ValueError("No packet tasks selected")

    device, dtype_name, dtype = _runtime(torch, args.device, args.dtype)
    prompt_text, prompt_identity = _prompt_text(args.prompt_text, args.prompt_file)
    processor_model = args.processor_model or args.model
    resolved_processor_revision = args.processor_revision
    if resolved_processor_revision is None and processor_model == args.model:
        resolved_processor_revision = args.model_revision
    model_identity = _artifact_identity(args.model, args.model_revision)
    processor_identity = _artifact_identity(
        processor_model, resolved_processor_revision
    )
    configuration = {
        "model": model_identity,
        "processor": processor_identity,
        "device": device,
        "dtype": dtype_name,
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
        "prompt": prompt_identity,
    }
    configuration_digest = _canonical_digest(configuration)
    load_started = time.monotonic()
    processor_kwargs = {}
    if processor_identity["kind"] == "remote" and resolved_processor_revision:
        processor_kwargs["revision"] = resolved_processor_revision
    processor = AutoProcessor.from_pretrained(processor_model, **processor_kwargs)
    model_kwargs = {"dtype": dtype, "use_safetensors": True}
    if model_identity["kind"] == "remote" and args.model_revision:
        model_kwargs["revision"] = args.model_revision
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        **model_kwargs,
    ).to(device).eval()
    # Training checkpoints persist ``use_cache=False`` for gradient
    # checkpointing. Re-enable the decoder KV cache for deterministic
    # inference; it changes runtime, not token selection.
    model.config.use_cache = True
    prompt_ids = None
    if prompt_text:
        prompt_ids = processor.get_prompt_ids(
            prompt_text, return_tensors="pt"
        ).to(device)
    load_elapsed = time.monotonic() - load_started

    rows = []
    for index, task in enumerate(tasks, start=1):
        result_path = output_dir / f"{task['call_id']}.json"
        cached = _load_cached_result(
            result_path,
            task=task,
            configuration_digest=configuration_digest,
        )
        if cached is not None:
            if cached.get("license_status") != args.license_status:
                cached["license_status"] = args.license_status
                _write_json(result_path, cached)
            rows.append(cached)
            print(f"[{index}/{len(tasks)}] {task['call_id']}: cached", flush=True)
            continue

        pcm16, source_rate = load_pcm16_mono(task["audio"])
        audio = resample_swr(pcm16, source_rate, 16000) / 32768.0
        inputs = processor(
            np.asarray(audio, dtype=np.float32),
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        features = inputs.input_features.to(device=device, dtype=dtype)
        attention_mask = inputs.attention_mask.to(device=device)
        started = time.monotonic()
        with torch.inference_mode():
            generation_options = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            }
            if args.language != "auto":
                generation_options.update(language=args.language, task="transcribe")
            if prompt_ids is not None:
                generation_options["prompt_ids"] = prompt_ids
            generated = model.generate(
                features,
                attention_mask=attention_mask,
                **generation_options,
            )
        elapsed = time.monotonic() - started
        text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        row = {
            "schema_version": 1,
            "benchmark_type": "transformers_whisper_text_only",
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model,
            "processor_model": processor_model,
            "configuration": configuration,
            "configuration_digest": configuration_digest,
            "audio_duration_sec": task["duration"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(task["duration"], 1e-9), 4),
            "device": device,
            "dtype": dtype_name,
            "language_mode": args.language,
            "text": text,
            "word_count": len(text.split()),
            "transcript": {"language": "aze", "text": text, "segments": []},
            "accuracy_status": "awaiting_owner_gold_evaluation",
            "license_status": args.license_status,
        }
        _write_json(result_path, row)
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] {task['call_id']}: "
            f"words={row['word_count']} rtf={row['real_time_factor']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "model": args.model,
        "processor_model": processor_model,
        "configuration": configuration,
        "configuration_digest": configuration_digest,
        "device": device,
        "dtype": dtype_name,
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 3),
        "word_count": sum(row["word_count"] for row in rows),
        "accuracy_status": "awaiting_owner_gold_evaluation",
        "license_status": args.license_status,
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
