from __future__ import annotations

"""Run the optional MOSS Transcribe + Diarize candidate on Gold packet clips."""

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


def _tasks(packet_dir: Path, call_ids: set[str] | None) -> list[dict]:
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if call_ids and call_id not in call_ids:
            continue
        audio_path = (packet_dir / raw["audio_file"]).resolve()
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
    if not tasks:
        raise ValueError("No packet tasks selected")
    return tasks


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="OpenMOSS-Team/MOSS-Transcribe-Diarize"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--prompt")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import (
        build_transcription_messages,
        generate_transcription,
        resolve_device,
    )

    packet_dir = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(packet_dir, set(args.calls) if args.calls else None)

    device = resolve_device(args.device)
    if args.device.startswith("cuda") and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    load_started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype="auto",
    ).to(dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    load_elapsed = time.time() - load_started

    rows = []
    for index, task in enumerate(tasks, start=1):
        result_path = output_dir / f"{task['call_id']}.json"
        if result_path.is_file():
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                cached.get("source_id") == task["source_id"]
                and cached.get("model") == args.model
                and str(cached.get("text", "")).strip()
            ):
                rows.append(cached)
                print(f"[{index}/{len(tasks)}] {task['call_id']}: cached", flush=True)
                continue

        messages = (
            build_transcription_messages(task["audio_path"], prompt=args.prompt)
            if args.prompt
            else build_transcription_messages(task["audio_path"])
        )
        started = time.time()
        generated = generate_transcription(
            model,
            processor,
            messages,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            device=device,
            dtype=dtype,
        )
        elapsed = time.time() - started
        text = str(generated["text"]).strip()
        segments = [
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "speaker": str(segment.speaker),
                "role": "unknown",
                "text": str(segment.text).strip(),
            }
            for segment in parse_transcript(text)
            if str(segment.text).strip()
        ]
        plain_text = " ".join(segment["text"] for segment in segments).strip()
        if not plain_text:
            plain_text = text
        row = {
            "schema_version": 1,
            "benchmark_type": "moss_transcribe_diarize_candidate",
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model,
            "audio_duration_sec": task["audio_duration_sec"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(
                elapsed / max(task["audio_duration_sec"], 1e-9), 4
            ),
            "device": str(device),
            "dtype": str(dtype).replace("torch.", ""),
            "text": plain_text,
            "raw_text": text,
            "word_count": len(plain_text.split()),
            "generated_tokens": int(generated["generated_tokens"]),
            "transcript": {
                "language": "aze",
                "text": plain_text,
                "segments": segments,
            },
            "accuracy_status": "awaiting_owner_gold_evaluation",
            "license_status": "apache-2.0",
        }
        _write_json(result_path, row)
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] {task['call_id']}: "
            f"words={row['word_count']} speakers={len({s['speaker'] for s in segments})} "
            f"rtf={row['real_time_factor']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "audio_duration_sec": round(
            sum(float(row["audio_duration_sec"]) for row in rows), 3
        ),
        "elapsed_sec": round(sum(float(row["elapsed_sec"]) for row in rows), 3),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "accuracy_status": "awaiting_owner_gold_evaluation",
        "license_status": "apache-2.0",
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
