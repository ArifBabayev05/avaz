from __future__ import annotations

"""Run a SeamlessM4T-v2 speech-to-text candidate on private Gold clips."""

import argparse
import hashlib
import json
import time
from pathlib import Path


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


def _tasks(packet: Path, selected: set[str]) -> list[dict]:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    tasks = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if selected and call_id not in selected:
            continue
        audio = (packet / raw["audio_file"]).resolve()
        tasks.append(
            {
                "call_id": call_id,
                "source_id": str(raw.get("source_id") or _source_id(audio)),
                "audio": audio,
                "duration": float(raw.get("audio_duration_sec") or 0.0),
            }
        )
    missing = sorted(selected - {task["call_id"] for task in tasks})
    if missing:
        raise ValueError(f"Unknown packet calls: {missing}")
    if not tasks:
        raise ValueError("No packet tasks selected")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--target-language", default="azj")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import librosa
    import numpy as np
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    packet = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(packet, set(args.calls or []))
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    load_started = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    load_elapsed = time.time() - load_started

    rows = []
    for index, task in enumerate(tasks, start=1):
        result_path = output_dir / f"{task['call_id']}.json"
        if result_path.is_file():
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                cached.get("source_id") == task["source_id"]
                and cached.get("model") == args.model
                and cached.get("target_language") == args.target_language
                and str(cached.get("text", "")).strip()
            ):
                rows.append(cached)
                print(f"[{index}/{len(tasks)}] {task['call_id']}: cached", flush=True)
                continue

        audio, _ = librosa.load(task["audio"], sr=16000, mono=True)
        inputs = processor(
            audio=np.asarray(audio, dtype=np.float32),
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {
            name: value.to(device=args.device, dtype=dtype)
            if value.is_floating_point()
            else value.to(args.device)
            for name, value in inputs.items()
        }
        started = time.time()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                tgt_lang=args.target_language,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        elapsed = time.time() - started
        token_ids = generated[0] if generated.ndim > 1 else generated
        text = processor.decode(token_ids.tolist(), skip_special_tokens=True).strip()
        row = {
            "schema_version": 1,
            "benchmark_type": "seamless_m4t_v2_text_only",
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model,
            "target_language": args.target_language,
            "audio_duration_sec": task["duration"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(task["duration"], 1e-9), 4),
            "device": args.device,
            "dtype": args.dtype,
            "text": text,
            "word_count": len(text.split()),
            "transcript": {"language": "aze", "text": text, "segments": []},
            "accuracy_status": "awaiting_owner_gold_evaluation",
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
        "target_language": args.target_language,
        "device": args.device,
        "dtype": args.dtype,
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 3),
        "word_count": sum(row["word_count"] for row in rows),
        "accuracy_status": "awaiting_owner_gold_evaluation",
        "license_status": "unverified",
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
