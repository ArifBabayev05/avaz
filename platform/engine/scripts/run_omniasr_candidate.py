from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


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
    return selected


def _cached(
    path: Path, *, source_id: str, model_card: str, language: str
) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = _read(path)
    except (OSError, json.JSONDecodeError):
        return None
    if (
        result.get("status") != "completed"
        or result.get("source_id") != source_id
        or result.get("model") != model_card
        or result.get("language") != language
    ):
        return None
    if _enforce_text_only_contract(result):
        _write(path, result)
    return result


def _enforce_text_only_contract(result: dict) -> bool:
    changed = False
    transcript = result.setdefault("transcript", {})
    if transcript.get("segments") != []:
        transcript["segments"] = []
        changed = True
    expected = {
        "source": "meta_omnilingual_asr_text_only",
        "text": True,
        "segment_roles": False,
        "time_alignment": False,
        "diarization": False,
    }
    if result.get("evaluation_capabilities") != expected:
        result["evaluation_capabilities"] = expected
        changed = True
    return changed


def _result(
    *,
    task: dict,
    text: str,
    model_card: str,
    language: str,
    elapsed_sec: float,
) -> dict:
    call_id = str(task["call_id"])
    duration = float(task.get("audio_duration_sec") or 0.0)
    result = {
        "schema_version": 1,
        "benchmark_type": "omnilingual_asr_text_only",
        "call_id": call_id,
        "source_id": str(task["source_id"]),
        "provider": "meta-open-source",
        "model": model_card,
        "language": language,
        "status": "completed",
        "text": text,
        "audio_duration_sec": duration,
        "elapsed_sec": round(elapsed_sec, 3),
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
        "evaluation_capabilities": {
            "source": "meta_omnilingual_asr_text_only",
            "text": True,
            "segment_roles": False,
            "time_alignment": False,
            "diarization": False,
        },
        "accuracy_status": "awaiting_adjudicated_gold",
    }
    _enforce_text_only_contract(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Meta Omnilingual ASR text candidate over a packet"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-card", default="omniASR_CTC_300M_v2")
    parser.add_argument("--language", default="aze_Latn")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    try:
        import torch
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    except (ImportError, OSError) as error:
        raise SystemExit(
            "Omnilingual ASR runtime is unavailable. Install the official "
            "omnilingual-asr package with its matching fairseq2 build."
        ) from error

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(
        packet, calls=set(args.calls or []), limit=args.limit
    )
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32

    rows: list[dict] = []
    cache_hits = 0
    pending: list[dict] = []
    for task in tasks:
        call_id = str(task["call_id"])
        destination = output / f"{call_id}.json"
        cached = _cached(
            destination,
            source_id=str(task["source_id"]),
            model_card=args.model_card,
            language=args.language,
        )
        if cached is None:
            pending.append(task)
        else:
            rows.append(cached)
            cache_hits += 1

    pipeline = None
    if pending:
        pipeline = ASRInferencePipeline(
            model_card=args.model_card, device=device, dtype=dtype
        )
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        audio_paths = [str(packet / row["audio_file"]) for row in batch]
        started = time.time()
        assert pipeline is not None
        texts = pipeline.transcribe(
            audio_paths,
            lang=[args.language] * len(batch),
            batch_size=args.batch_size,
        )
        elapsed = time.time() - started
        if len(texts) != len(batch):
            raise RuntimeError("Omnilingual ASR returned an incomplete batch")
        for task, raw_text in zip(batch, texts, strict=True):
            call_id = str(task["call_id"])
            text = str(raw_text).strip()
            result = _result(
                task=task,
                text=text,
                model_card=args.model_card,
                language=args.language,
                elapsed_sec=elapsed / len(batch),
            )
            _write(output / f"{call_id}.json", result)
            rows.append(result)
            print(
                f"[{len(rows)}/{len(tasks)}] {call_id}: "
                f"words={len(text.split())} elapsed={result['elapsed_sec']}s",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "provider": "meta-open-source",
        "model": args.model_card,
        "language": args.language,
        "device": device,
        "call_count": len(rows),
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(
            sum(float(row.get("audio_duration_sec") or 0.0) for row in rows), 3
        ),
        "elapsed_sec": round(
            sum(float(row.get("elapsed_sec") or 0.0) for row in rows), 3
        ),
    }
    _write(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
