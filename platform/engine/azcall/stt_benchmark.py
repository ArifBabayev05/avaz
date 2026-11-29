from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from typing import Iterable

from .audio import AudioInspector
from .quality import normalized_words
from .transcription import WhisperTranscriber


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    kind: str
    model: str
    runtime: str
    status: str
    commercial_use: str
    word_timestamps: bool
    native_diarization: bool
    source: str
    license: str | None = None
    language_code: str | None = None
    risk: str | None = None


def load_candidates(path: str | Path) -> dict[str, Candidate]:
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates: dict[str, Candidate] = {}
    fields = set(Candidate.__dataclass_fields__)
    for raw in registry.get("candidates", []):
        candidate = Candidate(**{key: value for key, value in raw.items() if key in fields})
        if candidate.id in candidates:
            raise ValueError(f"Duplicate candidate id: {candidate.id}")
        candidates[candidate.id] = candidate
    if not candidates:
        raise ValueError("Candidate registry is empty")
    return candidates


def file_source_id(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def packet_audio(packet_dir: str | Path) -> list[dict]:
    root = Path(packet_dir).resolve()
    tasks = json.loads((root / "tasks.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for task in tasks.get("calls", []):
        audio_path = (root / task["audio_file"]).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        source_id = str(task.get("source_id") or file_source_id(audio_path))
        rows.append(
            {
                "call_id": str(task["call_id"]),
                "source_id": source_id,
                "audio_path": audio_path,
                "duration_sec": float(task.get("audio_duration_sec", 0.0)),
            }
        )
    if not rows:
        raise ValueError("Benchmark packet has no audio tasks")
    return rows


def _finite_probability(value: float | None, default: float) -> float:
    if value is None:
        return default
    parsed = float(value)
    return parsed if math.isfinite(parsed) else default


def transcript_prediction(
    *,
    call_id: str,
    source_id: str,
    candidate: Candidate,
    audio_profile: dict,
    transcript,
) -> dict:
    segments: list[dict] = []
    for segment in transcript.segments:
        words = [
            {
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
                "text": word.text,
                "probability": round(_finite_probability(word.probability, 0.0), 4),
                "speaker": None,
                "role": None,
                "overlap": False,
                "speaker_confidence": None,
                "speaker_candidates": [],
                "attribution": "stt_only",
            }
            for word in segment.words
        ]
        segments.append(
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": segment.text,
                "avg_logprob": (
                    round(_finite_probability(segment.avg_logprob, 0.0), 4)
                    if segment.avg_logprob is not None
                    else None
                ),
                "no_speech_prob": (
                    round(_finite_probability(segment.no_speech_prob, 0.0), 4)
                    if segment.no_speech_prob is not None
                    else None
                ),
                "words": words,
            }
        )
    elapsed = float(transcript.elapsed_sec)
    duration = float(transcript.audio_duration_sec)
    return {
        "schema_version": 1,
        "benchmark_type": "stt_only",
        "call_id": call_id,
        "source_id": source_id,
        "candidate": asdict(candidate),
        "audio": audio_profile,
        "transcript": {
            "name": transcript.name,
            "model": transcript.model,
            "language": transcript.language,
            "language_probability": transcript.language_probability,
            "audio_duration_sec": duration,
            "speech_duration_sec": transcript.speech_duration_sec,
            "elapsed_sec": elapsed,
            "real_time_factor": round(elapsed / max(duration, 1e-9), 4),
            "segments": segments,
        },
        "role_mapping": {},
        "role_confidence": 0.0,
        "quality": {
            "decision": "benchmark_only",
            "score": None,
            "note": "Accuracy requires human-adjudicated AzCall gold.",
        },
    }


def prediction_tokens(prediction: dict) -> list[str]:
    segments = prediction.get("transcript", {}).get("segments", [])
    if segments:
        text = " ".join(str(segment.get("text", "")) for segment in segments)
    else:
        text = str(prediction.get("text", ""))
    return normalized_words(text)


def compare_predictions(left: dict, right: dict) -> dict:
    if left.get("source_id") != right.get("source_id"):
        raise ValueError("Predictions must have the same source_id")
    left_tokens = prediction_tokens(left)
    right_tokens = prediction_tokens(right)
    return {
        "left_words": len(left_tokens),
        "right_words": len(right_tokens),
        "token_agreement": round(
            SequenceMatcher(None, left_tokens, right_tokens, autojunk=False).ratio(),
            4,
        ),
        "word_count_delta_ratio": round(
            abs(len(left_tokens) - len(right_tokens)) / max(len(left_tokens), 1),
            4,
        ),
    }


def summarize_predictions(predictions: Iterable[dict]) -> dict:
    rows = list(predictions)
    if not rows:
        raise ValueError("At least one prediction is required")
    elapsed = [float(row["transcript"]["elapsed_sec"]) for row in rows]
    durations = [float(row["transcript"]["audio_duration_sec"]) for row in rows]
    rtfs = [float(row["transcript"]["real_time_factor"]) for row in rows]
    word_counts = [len(prediction_tokens(row)) for row in rows]
    return {
        "clip_count": len(rows),
        "audio_duration_sec": round(sum(durations), 3),
        "elapsed_sec": round(sum(elapsed), 3),
        "real_time_factor": round(sum(elapsed) / max(sum(durations), 1e-9), 4),
        "median_clip_real_time_factor": round(median(rtfs), 4),
        "word_count": sum(word_counts),
        "empty_clip_count": sum(count == 0 for count in word_counts),
        "accuracy_status": "awaiting_adjudicated_gold",
    }


def run_faster_whisper_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    candidate: Candidate,
    model: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
    resampler: str,
    context_prompt: str | None,
    call_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    if candidate.runtime not in {"faster-whisper", "transformers-or-converted-ct2"}:
        raise ValueError(f"Candidate {candidate.id} is not a faster-whisper model")
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError("No benchmark tasks were selected")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    transcriber = WhisperTranscriber(
        model_name=model,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        resampler=resampler,
    )
    inspector = AudioInspector()
    predictions: list[dict] = []
    started = time.time()
    for index, task in enumerate(tasks, start=1):
        call_id = task["call_id"]
        result_path = destination / f"{call_id}.json"
        if result_path.is_file():
            prediction = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            profile = inspector.inspect(task["audio_path"])
            transcript = transcriber.primary(
                task["audio_path"],
                audio_duration_sec=profile.duration_sec,
                speech_duration_sec=profile.vad_speech_sec,
                context_prompt=context_prompt,
            )
            prediction = transcript_prediction(
                call_id=call_id,
                source_id=task["source_id"],
                candidate=candidate,
                audio_profile=asdict(profile),
                transcript=transcript,
            )
            result_path.write_text(
                json.dumps(prediction, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        predictions.append(prediction)
        summary = {
            "schema_version": 1,
            "candidate": asdict(candidate),
            "model_argument": model,
            "device": device,
            "compute_type": compute_type,
            "resampler": resampler,
            "progress": {"completed": index, "total": len(tasks)},
            "wall_time_sec": round(time.time() - started, 3),
            "metrics": summarize_predictions(predictions),
        }
        (destination / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"[{index}/{len(tasks)}] {candidate.id} {call_id}: "
            f"rtf={prediction['transcript']['real_time_factor']}",
            flush=True,
        )
    return summary


def compare_result_directories(
    left_dir: str | Path, right_dir: str | Path
) -> dict:
    left_root = Path(left_dir)
    right_root = Path(right_dir)
    calls: list[dict] = []
    for left_path in sorted(left_root.glob("call_*.json")):
        right_path = right_root / left_path.name
        if not right_path.is_file():
            continue
        left = json.loads(left_path.read_text(encoding="utf-8"))
        right = json.loads(right_path.read_text(encoding="utf-8"))
        calls.append(
            {
                "call_id": left_path.stem,
                **compare_predictions(left, right),
            }
        )
    if not calls:
        raise ValueError("No matching prediction files were found")
    return {
        "call_count": len(calls),
        "mean_token_agreement": round(
            sum(call["token_agreement"] for call in calls) / len(calls), 4
        ),
        "mean_word_count_delta_ratio": round(
            sum(call["word_count_delta_ratio"] for call in calls) / len(calls), 4
        ),
        "calls": calls,
        "accuracy_status": "agreement_only_not_accuracy",
    }
