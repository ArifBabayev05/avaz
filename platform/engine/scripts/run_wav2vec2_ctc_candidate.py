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


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _tasks(packet: Path, selected: set[str] | None) -> list[dict]:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    tasks: list[dict] = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if selected and call_id not in selected:
            continue
        audio = (packet / str(raw["audio_file"])).resolve()
        if not audio.is_file():
            raise FileNotFoundError(audio)
        actual_source_id = _source_id(audio)
        manifest_source_id = str(raw.get("source_id") or "")
        if manifest_source_id and manifest_source_id != actual_source_id:
            raise ValueError(
                f"Packet source_id mismatch for {call_id}: "
                f"manifest={manifest_source_id} actual={actual_source_id}"
            )
        tasks.append(
            {
                "call_id": call_id,
                "source_id": actual_source_id,
                "audio": audio,
                "duration": float(raw.get("audio_duration_sec") or 0.0),
            }
        )
    if selected:
        missing = sorted(selected - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    return tasks


def _runtime(torch: Any, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return requested


def _cached(
    path: Path,
    *,
    call_id: str,
    source_id: str,
    model_id: str,
    model_revision: str,
    adapter_source_id: str | None,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        payload.get("status") != "completed"
        or payload.get("call_id") != call_id
        or payload.get("source_id") != source_id
        or payload.get("model") != model_id
        or payload.get("model_revision") != model_revision
        or payload.get("adapter_source_id") != adapter_source_id
        or "text" not in payload
    ):
        return None
    return payload


def _read_16khz_mono(path: Path) -> Any:
    """Decode PBX audio without adding a second audio dependency stack."""
    from azcall.audio import load_pcm16_mono, resample_swr

    samples, sample_rate = load_pcm16_mono(path)
    normalized = samples.astype("float32") / 32768.0
    return resample_swr(normalized, int(sample_rate), 16000)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local Hugging Face Wav2Vec2 CTC model over a review packet"
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--revision", required=True, help="Pinned Hugging Face model commit"
    )
    parser.add_argument("--adapter")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()

    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")

    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    torch.set_num_threads(args.cpu_threads)
    device = _runtime(torch, args.device)
    model_dir = Path(args.model_dir).resolve()
    adapter_path = Path(args.adapter).resolve() if args.adapter else model_dir / "adapter.az.pt"
    adapter_source_id = _source_id(adapter_path) if adapter_path.is_file() else None
    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    tasks = _tasks(packet, set(args.calls) if args.calls else None)
    rows = []
    pending = []
    cache_hits = 0
    for task in tasks:
        cached = _cached(
            output / f"{task['call_id']}.json",
            call_id=task["call_id"],
            source_id=task["source_id"],
            model_id=args.model_id,
            model_revision=args.revision,
            adapter_source_id=adapter_source_id,
        )
        if cached is None:
            pending.append(task)
        else:
            rows.append(cached)
            cache_hits += 1

    adapter_audit = {"loaded": False, "missing_keys": 0, "unexpected_keys": 0}
    load_elapsed = 0.0
    if pending:
        load_started = time.time()
        processor = Wav2Vec2Processor.from_pretrained(
            model_dir, local_files_only=True
        )
        model = Wav2Vec2ForCTC.from_pretrained(
            model_dir, local_files_only=True
        )
        if adapter_path.is_file():
            state = torch.load(adapter_path, map_location="cpu", weights_only=True)
            result = model.load_state_dict(state, strict=False)
            adapter_audit = {
                "loaded": True,
                "path": str(adapter_path),
                "source_id": adapter_source_id,
                "missing_keys": len(result.missing_keys),
                "unexpected_keys": len(result.unexpected_keys),
            }
        model.to(device).eval()
        load_elapsed = time.time() - load_started

    for index, task in enumerate(pending, start=1):
        destination = output / f"{task['call_id']}.json"
        started = time.time()
        audio = _read_16khz_mono(task["audio"])
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        predicted = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(predicted)[0].strip()
        elapsed = time.time() - started
        row = {
            "schema_version": 1,
            "benchmark_type": "wav2vec2_ctc_text_only",
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model_id,
            "model_revision": args.revision,
            "adapter_source_id": adapter_source_id,
            "device": device,
            "status": "completed",
            "audio_duration_sec": task["duration"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(task["duration"], 1e-9), 4),
            "text": text,
            "word_count": len(text.split()),
            "transcript": {
                "language": "az",
                "text": text,
                "segments": [],
            },
            "diarization": {"turns": [], "overlap_intervals": []},
            "capabilities": {
                "word_timestamps_returned": False,
                "speaker_labels_returned": False,
            },
            "adapter": adapter_audit,
            "accuracy_status": "awaiting_adjudicated_gold",
            "production_eligible": False,
        }
        _write_json(destination, row)
        rows.append(row)
        print(
            f"[{index}/{len(pending)}] {task['call_id']}: "
            f"words={row['word_count']} rtf={row['real_time_factor']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "model": args.model_id,
        "model_revision": args.revision,
        "adapter_source_id": adapter_source_id,
        "device": device,
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 3),
        "word_count": sum(row["word_count"] for row in rows),
        "adapter": adapter_audit,
        "accuracy_status": "awaiting_adjudicated_gold",
        "production_eligible": False,
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
