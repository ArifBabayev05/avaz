from __future__ import annotations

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


def _tasks(packet_dir: Path, call_ids: set[str] | None, limit: int | None) -> list[dict]:
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if call_ids and call_id not in call_ids:
            continue
        audio_path = (packet_dir / raw["audio_file"]).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        tasks.append(
            {
                "call_id": call_id,
                "source_id": str(raw.get("source_id") or _source_id(audio_path)),
                "audio_path": audio_path,
                "audio_duration_sec": float(raw.get("audio_duration_sec") or 0.0),
            }
        )
    if call_ids:
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError("No packet tasks selected")
    return tasks


def _load_cached_result(path: Path, *, task: dict, model: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        cached.get("source_id") != task["source_id"]
        or cached.get("call_id") != task["call_id"]
        or cached.get("model") != model
        or not str(cached.get("text", "")).strip()
    ):
        return None
    cached.setdefault(
        "transcript",
        {
            "language": str(cached.get("language") or "aze"),
            "text": str(cached["text"]).strip(),
            "segments": [],
        },
    )
    return cached


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _runtime(torch: Any, device: str, dtype: str) -> tuple[str, Any, str]:
    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this environment")

    resolved_dtype = dtype
    if dtype == "auto":
        resolved_dtype = "bfloat16" if resolved_device == "cuda" else "float32"
    if resolved_device == "cpu" and resolved_dtype != "float32":
        raise ValueError("CPU Qwen ASR requires float32 for this benchmark runner")
    dtype_value = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[resolved_dtype]
    return resolved_device, dtype_value, resolved_dtype


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an optional Qwen3-ASR Hugging Face candidate"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument(
        "--context",
        default="Azərbaycan dilində sözbəsöz transkripsiya.",
    )
    args = parser.parse_args()

    import torch
    from qwen_asr import Qwen3ASRModel

    torch.set_num_threads(args.cpu_threads)
    device, dtype, dtype_name = _runtime(torch, args.device, args.dtype)
    packet_dir = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(
        packet_dir,
        set(args.calls) if args.calls else None,
        args.limit,
    )

    cached_rows: list[dict] = []
    for task in tasks:
        result_path = output_dir / f"{task['call_id']}.json"
        cached = _load_cached_result(result_path, task=task, model=args.model)
        if cached is None:
            break
        cached_rows.append(cached)
    if len(cached_rows) == len(tasks):
        for index, (task, cached) in enumerate(
            zip(tasks, cached_rows, strict=True), start=1
        ):
            _write_json(output_dir / f"{task['call_id']}.json", cached)
            print(
                f"[{index}/{len(tasks)}] {task['call_id']}: cached "
                f"words={cached['word_count']} rtf={cached['real_time_factor']}",
                flush=True,
            )
        summary = {
            "schema_version": 1,
            "model": args.model,
            "device": device,
            "dtype": dtype_name,
            "model_load_sec": 0.0,
            "clip_count": len(cached_rows),
            "cache_hit_count": len(cached_rows),
            "audio_duration_sec": round(
                sum(row["audio_duration_sec"] for row in cached_rows), 3
            ),
            "elapsed_sec": round(sum(row["elapsed_sec"] for row in cached_rows), 3),
            "word_count": sum(row["word_count"] for row in cached_rows),
            "accuracy_status": "awaiting_adjudicated_gold",
            "license_status": "unverified",
        }
        _write_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    load_started = time.time()
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        device_map=device,
        dtype=dtype,
        attn_implementation="eager",
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens,
    )
    load_elapsed = time.time() - load_started

    rows: list[dict] = []
    cache_hits = 0
    for index, task in enumerate(tasks, start=1):
        result_path = output_dir / f"{task['call_id']}.json"
        cached = _load_cached_result(result_path, task=task, model=args.model)
        if cached is not None:
            cache_hits += 1
            _write_json(result_path, cached)
            rows.append(cached)
            print(
                f"[{index}/{len(tasks)}] {task['call_id']}: cached "
                f"words={cached['word_count']} rtf={cached['real_time_factor']}",
                flush=True,
            )
            continue
        started = time.time()
        outputs = model.transcribe(
            audio=str(task["audio_path"]),
            context=args.context,
            language=None,
            return_time_stamps=False,
        )
        elapsed = time.time() - started
        if len(outputs) != 1:
            raise ValueError("Qwen ASR returned an unexpected result count")
        output = outputs[0]
        text = str(output.text).strip()
        row = {
            "schema_version": 1,
            "benchmark_type": "qwen3_asr_text_only",
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model,
            "language": str(output.language or ""),
            "audio_duration_sec": task["audio_duration_sec"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(
                elapsed / max(task["audio_duration_sec"], 1e-9), 4
            ),
            "device": device,
            "dtype": dtype_name,
            "text": text,
            "transcript": {
                "language": "aze",
                "text": text,
                "segments": [],
            },
            "word_count": len(text.split()),
            "accuracy_status": "awaiting_adjudicated_gold",
            "license_status": "unverified",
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
        "device": device,
        "dtype": dtype_name,
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 3),
        "word_count": sum(row["word_count"] for row in rows),
        "accuracy_status": "awaiting_adjudicated_gold",
        "license_status": "unverified",
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
