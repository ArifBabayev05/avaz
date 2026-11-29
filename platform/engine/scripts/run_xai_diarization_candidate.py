from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from azcall.openrouter_stt import load_env_value, transcribe


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _normalized_word(raw: dict) -> dict | None:
    text = str(raw.get("word", raw.get("text", ""))).strip()
    try:
        start = float(raw["start"])
        end = float(raw["end"])
    except (KeyError, TypeError, ValueError):
        return None
    if not text or end <= start:
        return None
    speaker = str(raw.get("speaker", "unknown"))
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "text": text,
        "speaker": speaker,
        "role": "unknown",
        "overlap": False,
    }


def _mark_overlap(words: list[dict]) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for index, word in enumerate(words):
        overlaps = [
            other
            for other_index, other in enumerate(words)
            if other_index != index
            and other["speaker"] != word["speaker"]
            and min(word["end"], other["end"]) > max(word["start"], other["start"])
        ]
        if overlaps:
            word["overlap"] = True
            intervals.extend(
                (
                    max(word["start"], other["start"]),
                    min(word["end"], other["end"]),
                )
                for other in overlaps
            )
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + 0.08:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(round(start, 3), round(end, 3)) for start, end in merged]


def _turns(words: list[dict]) -> list[dict]:
    turns: list[dict] = []
    for word in sorted(words, key=lambda item: (item["start"], item["end"])):
        if (
            turns
            and turns[-1]["speaker"] == word["speaker"]
            and word["start"] <= turns[-1]["end"] + 0.35
        ):
            turns[-1]["end"] = max(turns[-1]["end"], word["end"])
        else:
            turns.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "speaker": word["speaker"],
                }
            )
    return turns


def _segments(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    for word in sorted(words, key=lambda item: (item["start"], item["end"])):
        if (
            segments
            and segments[-1]["speaker"] == word["speaker"]
            and word["start"] <= segments[-1]["end"] + 0.35
        ):
            segment = segments[-1]
            segment["end"] = max(segment["end"], word["end"])
            segment["words"].append(word)
            segment["text"] = " ".join(item["text"] for item in segment["words"])
            segment["overlap"] = segment["overlap"] or word["overlap"]
        else:
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "speaker": word["speaker"],
                    "role": "unknown",
                    "text": word["text"],
                    "words": [word],
                    "overlap": word["overlap"],
                }
            )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark xAI word-level speaker diarization through OpenRouter"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="x-ai/grok-stt-1.0")
    parser.add_argument("--language", default="az")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    args = parser.parse_args()

    if not 0.0 <= args.vad_threshold <= 1.0:
        parser.error("--vad-threshold must be between 0 and 1")
    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
    if not api_key:
        api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("OPENROUTER_API_KEY is not configured")

    packet = args.packet.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for index, call in enumerate(manifest.get("calls", []), start=1):
        call_id = str(call["call_id"])
        destination = output / f"{call_id}.json"
        if destination.is_file():
            stored = json.loads(destination.read_text(encoding="utf-8"))
            if (
                stored.get("status") == "completed"
                and stored.get("source_id") == call.get("source_id")
                and stored.get("configuration", {}).get("vad_threshold")
                == args.vad_threshold
            ):
                rows.append(stored)
                print(f"[{index}/{len(manifest['calls'])}] {call_id}: cached", flush=True)
                continue

        started = time.time()
        try:
            response, elapsed = transcribe(
                audio_path=packet / call["audio_file"],
                model=args.model,
                api_key=api_key,
                language=args.language,
                timeout_sec=args.timeout_sec,
                response_format="verbose_json",
                timestamp_granularities=["word"],
                provider_options={
                    "xai": {
                        "diarize": True,
                        "vad_threshold": args.vad_threshold,
                    }
                },
            )
            words = [
                normalized
                for raw in response.get("words", [])
                if (normalized := _normalized_word(raw)) is not None
            ]
            if not words:
                raise ValueError("xAI returned no timestamped words")
            overlaps = _mark_overlap(words)
            speaker_count = len({word["speaker"] for word in words})
            duration = float(call.get("audio_duration_sec") or response.get("duration") or 0)
            row = {
                "schema_version": 1,
                "benchmark_type": "xai_word_speaker_candidate",
                "call_id": call_id,
                "source_id": call["source_id"],
                "provider": "openrouter/xai",
                "model": args.model,
                "status": "completed",
                "audio_duration_sec": duration,
                "elapsed_sec": round(elapsed, 3),
                "reported_cost": (response.get("usage") or {}).get("cost"),
                "configuration": {"vad_threshold": args.vad_threshold},
                "transcript": {
                    "audio_duration_sec": duration,
                    "text": str(response.get("text", "")).strip(),
                    "segments": _segments(words),
                },
                "diarization": {
                    "turns": _turns(words),
                    "overlap_intervals": overlaps,
                    "speaker_count": speaker_count,
                },
                "capabilities": {
                    "word_timestamps_returned": True,
                    "speaker_labels_returned": True,
                },
            }
        except Exception as error:
            row = {
                "schema_version": 1,
                "benchmark_type": "xai_word_speaker_candidate",
                "call_id": call_id,
                "source_id": call["source_id"],
                "provider": "openrouter/xai",
                "model": args.model,
                "status": "failed",
                "elapsed_sec": round(time.time() - started, 3),
                "configuration": {"vad_threshold": args.vad_threshold},
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            }
        _write_json(destination, row)
        rows.append(row)
        print(
            f"[{index}/{len(manifest['calls'])}] {call_id}: {row['status']}",
            flush=True,
        )

    completed = [row for row in rows if row["status"] == "completed"]
    summary = {
        "schema_version": 1,
        "provider": "openrouter/xai",
        "model": args.model,
        "vad_threshold": args.vad_threshold,
        "clip_count": len(rows),
        "completed_clip_count": len(completed),
        "failed_clip_count": len(rows) - len(completed),
        "speaker_counts": {
            row["call_id"]: row["diarization"]["speaker_count"] for row in completed
        },
        "audio_duration_sec": round(
            sum(float(row.get("audio_duration_sec") or 0) for row in completed), 3
        ),
        "elapsed_sec": round(sum(float(row["elapsed_sec"]) for row in rows), 3),
        "total_reported_cost": round(
            sum(float(row.get("reported_cost") or 0) for row in completed), 8
        ),
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
