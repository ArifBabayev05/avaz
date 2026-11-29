from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _tasks(
    packet: Path, *, calls: set[str], limit: int | None
) -> list[dict]:
    manifest = _read(packet / "tasks.json")
    selected = [
        row
        for row in manifest.get("calls", [])
        if not calls or str(row["call_id"]) in calls
    ]
    missing = calls - {str(row["call_id"]) for row in selected}
    if missing:
        raise ValueError(f"Unknown packet calls: {sorted(missing)}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("No packet tasks selected")
    for row in selected:
        audio_path = (packet / str(row["audio_file"])).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        row["resolved_audio_path"] = str(audio_path)
    return selected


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
    repository: str,
    revision: str,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = _read(path)
    except (OSError, json.JSONDecodeError):
        return None
    if (
        result.get("status") != "completed"
        or result.get("call_id") != call_id
        or result.get("source_id") != source_id
        or result.get("model") != repository
        or result.get("model_revision") != revision
        or "text" not in result
    ):
        return None
    return result


def _install_soundfile_loader(
    model: Any, torch: Any, torchaudio: Any, sf: Any
) -> None:
    """Replace the model's ffmpeg-only loader with an in-process WAV loader."""

    def load_audio(audio_path: str, sample_rate: int = 16000):
        samples, source_rate = sf.read(
            audio_path, dtype="float32", always_2d=True
        )
        waveform = torch.from_numpy(samples).mean(dim=1)
        if int(source_rate) != int(sample_rate):
            waveform = torchaudio.functional.resample(
                waveform, int(source_rate), int(sample_rate)
            )
        return waveform.contiguous()

    module = importlib.import_module(model.model.__class__.__module__)
    module.load_audio = load_audio


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a pinned GigaAM Multilingual CTC candidate over a packet"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--repository", default="ai-sage/GigaAM-Multilingual"
    )
    parser.add_argument(
        "--revision",
        required=True,
        help="Pinned Hugging Face commit for the CTC branch",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")

    try:
        import soundfile as sf
        import torch
        import torchaudio
        from transformers import AutoModel
    except (ImportError, OSError) as error:
        raise SystemExit(
            "GigaAM runtime is unavailable. Install torch 2.10, torchaudio "
            "2.10, transformers 5, hydra-core and omegaconf."
        ) from error

    torch.set_num_threads(args.cpu_threads)
    device = _runtime(torch, args.device)
    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(
        packet, calls=set(args.calls or []), limit=args.limit
    )

    rows: list[dict] = []
    cache_hits = 0
    pending: list[dict] = []
    for task in tasks:
        call_id = str(task["call_id"])
        cached = _cached(
            output / f"{call_id}.json",
            call_id=call_id,
            source_id=str(task["source_id"]),
            repository=args.repository,
            revision=args.revision,
        )
        if cached is None:
            pending.append(task)
        else:
            rows.append(cached)
            cache_hits += 1

    model_load_sec = 0.0
    if pending:
        load_started = time.time()
        model = AutoModel.from_pretrained(
            args.repository,
            revision=args.revision,
            trust_remote_code=True,
        ).to(device)
        model.eval()
        _install_soundfile_loader(model, torch, torchaudio, sf)
        model_load_sec = time.time() - load_started

        for index, task in enumerate(pending, start=1):
            started = time.time()
            with torch.inference_mode():
                raw_text = model.transcribe(task["resolved_audio_path"])
            elapsed = time.time() - started
            text = str(raw_text).strip()
            duration = float(task.get("audio_duration_sec") or 0.0)
            call_id = str(task["call_id"])
            result = {
                "schema_version": 1,
                "benchmark_type": "gigaam_multilingual_ctc_text_only",
                "call_id": call_id,
                "source_id": str(task["source_id"]),
                "provider": "ai-sage-open-source",
                "model": args.repository,
                "model_revision": args.revision,
                "device": device,
                "status": "completed",
                "text": text,
                "audio_duration_sec": duration,
                "elapsed_sec": round(elapsed, 3),
                "real_time_factor": round(elapsed / max(duration, 1e-9), 4),
                "transcript": {
                    "language": "aze",
                    "text": text,
                    "audio_duration_sec": duration,
                    "segments": [],
                },
                "diarization": {"turns": [], "overlap_intervals": []},
                "capabilities": {
                    "word_timestamps_returned": False,
                    "speaker_labels_returned": False,
                },
                "accuracy_status": "awaiting_adjudicated_gold",
                "production_eligible": False,
            }
            _write(output / f"{call_id}.json", result)
            rows.append(result)
            print(
                f"[{index}/{len(pending)}] {call_id}: "
                f"words={len(text.split())} rtf={result['real_time_factor']}",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "provider": "ai-sage-open-source",
        "model": args.repository,
        "model_revision": args.revision,
        "device": device,
        "call_count": len(rows),
        "cache_hit_count": cache_hits,
        "model_load_sec": round(model_load_sec, 3),
        "audio_duration_sec": round(
            sum(float(row.get("audio_duration_sec") or 0.0) for row in rows), 3
        ),
        "elapsed_sec": round(
            sum(float(row.get("elapsed_sec") or 0.0) for row in rows), 3
        ),
        "production_eligible": False,
    }
    _write(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
