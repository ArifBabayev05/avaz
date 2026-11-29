from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


RUNNER_VERSION = "dolphin-onnx-cpu-v1"


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _tasks(packet: Path, selected: set[str] | None) -> list[dict]:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    tasks: list[dict] = []
    for row in manifest.get("calls", []):
        call_id = str(row["call_id"])
        if selected and call_id not in selected:
            continue
        audio = (packet / str(row["audio_file"])).resolve()
        source_id = _source_id(audio)
        expected = str(row.get("source_id") or "")
        if expected and expected != source_id:
            raise ValueError(f"Packet source_id mismatch: {call_id}")
        tasks.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio": audio,
                "duration": float(row.get("audio_duration_sec") or 0.0),
            }
        )
    if selected:
        missing = sorted(selected - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    return tasks


def _cached(
    path: Path,
    *,
    task: dict,
    model_id: str,
    model_revision: str,
    runtime_revision: str,
    quantization: str,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected = {
        "status": "completed",
        "call_id": task["call_id"],
        "source_id": task["source_id"],
        "model": model_id,
        "model_revision": model_revision,
        "runtime_revision": runtime_revision,
        "quantization": quantization,
        "runner_version": RUNNER_VERSION,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        return None
    return payload if str(payload.get("text") or "").strip() else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Apache-2.0 Dolphin ESPnet AED ONNX candidate"
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--runtime-revision", required=True)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--language", default="az-AZ")
    parser.add_argument("--quantization", default="int8")
    args = parser.parse_args()

    import onnx_asr

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(packet, set(args.calls) if args.calls else None)

    rows: list[dict] = []
    pending: list[dict] = []
    for task in tasks:
        cached = _cached(
            output / f"{task['call_id']}.json",
            task=task,
            model_id=args.model_id,
            model_revision=args.model_revision,
            runtime_revision=args.runtime_revision,
            quantization=args.quantization,
        )
        (rows if cached is not None else pending).append(cached or task)

    load_elapsed = 0.0
    if pending:
        started = time.time()
        model = onnx_asr.load_model(
            "espnet-aed",
            path=Path(args.model_dir).resolve(),
            quantization=args.quantization,
            providers=["CPUExecutionProvider"],
        )
        load_elapsed = time.time() - started

    for index, task in enumerate(pending, start=1):
        started = time.time()
        text = str(model.recognize(task["audio"], language=args.language)).strip()
        elapsed = time.time() - started
        row = {
            "schema_version": 1,
            "benchmark_type": "dolphin_espnet_aed_text_only",
            "runner_version": RUNNER_VERSION,
            "call_id": task["call_id"],
            "source_id": task["source_id"],
            "provider": "huggingface_local",
            "model": args.model_id,
            "model_revision": args.model_revision,
            "runtime_revision": args.runtime_revision,
            "runtime": "onnxruntime-cpu",
            "quantization": args.quantization,
            "language": args.language,
            "status": "completed",
            "audio_duration_sec": task["duration"],
            "elapsed_sec": round(elapsed, 3),
            "real_time_factor": round(elapsed / max(task["duration"], 1e-9), 4),
            "text": text,
            "word_count": len(text.split()),
            "transcript": {"language": "az", "text": text, "segments": []},
            "diarization": {"turns": [], "overlap_intervals": []},
            "capabilities": {
                "word_timestamps_returned": False,
                "speaker_labels_returned": False,
            },
            "license": "apache-2.0",
            "accuracy_status": "awaiting_adjudicated_gold",
            "production_eligible": False,
        }
        _write_json(output / f"{task['call_id']}.json", row)
        rows.append(row)
        print(
            f"[{index}/{len(pending)}] {task['call_id']}: "
            f"words={row['word_count']} rtf={row['real_time_factor']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "model": args.model_id,
        "model_revision": args.model_revision,
        "runtime_revision": args.runtime_revision,
        "runtime": "onnxruntime-cpu",
        "quantization": args.quantization,
        "language": args.language,
        "model_load_sec": round(load_elapsed, 3),
        "clip_count": len(rows),
        "cache_hit_count": len(rows) - len(pending),
        "audio_duration_sec": round(sum(row["audio_duration_sec"] for row in rows), 3),
        "elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 3),
        "word_count": sum(row["word_count"] for row in rows),
        "license": "apache-2.0",
        "accuracy_status": "awaiting_adjudicated_gold",
        "production_eligible": False,
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
