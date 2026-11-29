from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from azcall.openrouter_stt import load_env_value, transcribe
from azcall.quality import normalized_words
from azcall.stt_benchmark import file_source_id


def _configuration(*, model: str, language: str | None) -> dict:
    return {
        "model": model,
        "language_hint": language,
    }


def _validated_audio_path(packet: Path, call: dict) -> Path:
    audio = (packet / str(call["audio_file"])).resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    actual_source_id = file_source_id(audio)
    if str(call.get("source_id") or "") != actual_source_id:
        raise ValueError(
            f"{call.get('call_id', 'unknown')} source_id does not match audio content"
        )
    return audio


def _load_cached_result(
    path: Path,
    *,
    call: dict,
    model: str,
    language: str | None,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected = _configuration(model=model, language=language)
    if (
        stored.get("status") != "completed"
        or stored.get("provider") != "openrouter"
        or stored.get("call_id") != str(call["call_id"])
        or stored.get("source_id") != str(call["source_id"])
        or stored.get("model") != model
        or stored.get("configuration") != expected
        or not str(stored.get("text") or "").strip()
    ):
        return None
    return stored


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _transcribe_with_retry(*, attempts: int, backoff_sec: float, **kwargs):
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            return transcribe(**kwargs)
        except (OSError, RuntimeError, ValueError) as error:
            message = str(error).lower()
            retryable = isinstance(error, OSError) or any(
                marker in message
                for marker in (
                    "empty transcript",
                    "no transcript text",
                    "http 408",
                    "http 429",
                    "http 500",
                    "http 502",
                    "http 503",
                    "http 504",
                )
            )
            if not retryable or attempt == attempts:
                raise
            time.sleep(backoff_sec * attempt)
    raise RuntimeError("STT retry loop terminated unexpectedly")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an OpenRouter transcription model over a benchmark packet"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", default="az", help="Use 'auto' to omit the hint")
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=float, default=2.0)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    args = parser.parse_args()

    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing from the local env file")
    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    selected_calls = set(args.calls or [])
    calls = [
        call
        for call in manifest.get("calls", [])
        if not selected_calls or str(call["call_id"]) in selected_calls
    ]
    missing = selected_calls - {str(call["call_id"]) for call in calls}
    if missing:
        raise ValueError(f"Unknown packet calls: {sorted(missing)}")
    rows: list[dict] = []
    cache_hits = 0
    for index, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        audio = _validated_audio_path(packet, call)
        destination = output / f"{call_id}.json"
        stored = _load_cached_result(
            destination,
            call=call,
            model=args.model,
            language=args.language,
        )
        if stored is not None:
            rows.append(stored)
            cache_hits += 1
            print(f"[{index}/{len(calls)}] {call_id}: cached", flush=True)
            continue
        started = time.time()
        try:
            response, elapsed = _transcribe_with_retry(
                attempts=args.max_attempts,
                backoff_sec=args.retry_backoff_sec,
                audio_path=audio,
                model=args.model,
                api_key=api_key,
                language=args.language,
                timeout_sec=args.timeout_sec,
            )
            text = str(response.get("text", "")).strip()
            if not text:
                raise ValueError("Provider returned an empty transcript")
            duration = float(call.get("audio_duration_sec") or 0.0)
            row = {
                "schema_version": 1,
                "benchmark_type": "openrouter_stt_text_only",
                "call_id": call_id,
                "source_id": call["source_id"],
                "provider": "openrouter",
                "model": args.model,
                "configuration": _configuration(
                    model=args.model,
                    language=args.language,
                ),
                "status": "completed",
                "audio_duration_sec": duration,
                "elapsed_sec": round(elapsed, 3),
                "text": text,
                "word_count": len(normalized_words(text)),
                "reported_cost": response.get("usage", {}).get("cost"),
                "transcript": {
                    "audio_duration_sec": duration,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": duration,
                            "text": text,
                            "words": [],
                            "role": "unknown",
                            "overlap": False,
                        }
                    ],
                },
                "diarization": {"turns": []},
                "capabilities": {
                    "word_timestamps_returned": False,
                    "speaker_labels_returned": False,
                },
                "evaluation_capabilities": {
                    "source": "openrouter_stt_text_only",
                    "text": True,
                    "segment_roles": False,
                    "time_alignment": False,
                    "diarization": False,
                },
            }
        except Exception as error:
            row = {
                "schema_version": 1,
                "benchmark_type": "openrouter_stt_text_only",
                "call_id": call_id,
                "source_id": call["source_id"],
                "provider": "openrouter",
                "model": args.model,
                "configuration": _configuration(
                    model=args.model,
                    language=args.language,
                ),
                "status": "failed",
                "audio_duration_sec": call.get("audio_duration_sec"),
                "elapsed_sec": round(time.time() - started, 3),
                "text": "",
                "word_count": 0,
                "reported_cost": None,
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            }
        _write_json(destination, row)
        rows.append(row)
        print(f"[{index}/{len(calls)}] {call_id}: {row['status']}", flush=True)

    completed = [row for row in rows if row["status"] == "completed"]
    summary = {
        "schema_version": 1,
        "provider": "openrouter",
        "model": args.model,
        "configuration": _configuration(
            model=args.model,
            language=args.language,
        ),
        "clip_count": len(rows),
        "completed_clip_count": len(completed),
        "failed_clip_count": len(rows) - len(completed),
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(
            sum(float(row.get("audio_duration_sec") or 0) for row in rows), 3
        ),
        "elapsed_sec": round(sum(float(row["elapsed_sec"]) for row in rows), 3),
        "total_reported_cost": round(
            sum(float(row.get("reported_cost") or 0) for row in rows), 8
        ),
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
