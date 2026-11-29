#!/usr/bin/env python
"""Reuse owner Gold only for byte-identical calls in ``sounds_2``.

The private Gold packet contains short clips cut from the original calls. This
script maps a new full call to those clips by SHA-256, evaluates the existing
prediction, and publishes privacy-safe aggregate metrics. It never copies Gold
transcript text into the public dashboard dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from azcall.annotation_packet import _clip_prediction  # noqa: E402
from azcall.audio import AudioInspector  # noqa: E402
from azcall.evaluation import evaluate_prediction  # noqa: E402


def content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def pcm_content_id(path: Path) -> str:
    """Hash decoded WAV samples so harmless container metadata changes still match."""
    digest = hashlib.sha256()
    with wave.open(str(path), "rb") as audio:
        digest.update(
            (
                f"{audio.getnchannels()}:{audio.getsampwidth()}:"
                f"{audio.getframerate()}:{audio.getnframes()}"
            ).encode("ascii")
        )
        while frames := audio.readframes(1024 * 1024):
            digest.update(frames)
    return digest.hexdigest()[:16]


def word_error_count(metrics: dict, key: str = "word_errors") -> tuple[int, int]:
    errors = metrics.get(key)
    if not isinstance(errors, dict):
        return 0, 0
    count = sum(
        int(errors.get(name, 0))
        for name in ("substitutions", "deletions", "insertions")
    )
    return count, int(errors.get("reference_words", 0))


def percent_accuracy(errors: int, reference_words: int) -> float | None:
    if reference_words <= 0:
        return None
    return round(100 * (1 - errors / reference_words), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--packet",
        type=Path,
        default=ROOT / "work/gold-review-targeted-v05-private",
    )
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "sounds/sounds_2")
    parser.add_argument(
        "--source-audio-dir",
        type=Path,
        default=ROOT / "sounds",
        help="Original full calls from which the owner Gold clips were cut",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=ROOT / "work/sounds_2_results",
    )
    parser.add_argument(
        "--private-output",
        type=Path,
        default=ROOT / "work/sounds_2_gold_reuse/evaluation.json",
    )
    parser.add_argument(
        "--public-output",
        type=Path,
        default=ROOT / "public/data/sounds_2_gold_evaluation.json",
    )
    args = parser.parse_args()

    packet = args.packet.resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    tasks_by_source: dict[str, list[dict]] = {}
    for task in tasks.get("calls", []):
        source_id = str(task.get("clip_provenance", {}).get("original_source_id", ""))
        if source_id:
            tasks_by_source.setdefault(source_id, []).append(task)

    source_by_pcm: dict[str, str] = {}
    ambiguous_pcm_ids: set[str] = set()
    for source_audio in sorted(args.source_audio_dir.resolve().glob("*.wav")):
        source_id = content_id(source_audio)
        if source_id not in tasks_by_source:
            continue
        pcm_id = pcm_content_id(source_audio)
        existing = source_by_pcm.get(pcm_id)
        if existing is not None and existing != source_id:
            ambiguous_pcm_ids.add(pcm_id)
            continue
        source_by_pcm[pcm_id] = source_id
    for pcm_id in ambiguous_pcm_ids:
        source_by_pcm.pop(pcm_id, None)

    matched_calls = []
    private_rows = []
    total_errors = 0
    total_words = 0
    sa_errors = 0
    sa_words = 0

    audio_files = sorted(args.audio_dir.resolve().glob("*.wav"))
    for audio in audio_files:
        source_id = content_id(audio)
        match_method = "exact_file_sha256"
        if source_id not in tasks_by_source:
            source_id = source_by_pcm.get(pcm_content_id(audio), "")
            match_method = "exact_pcm_sha256"
        matching_tasks = tasks_by_source.get(source_id, [])
        prediction_path = args.prediction_dir.resolve() / f"{audio.stem}.json"
        if not matching_tasks or not prediction_path.is_file():
            continue

        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        call_errors = 0
        call_words = 0
        call_rows = []
        for task in matching_tasks:
            provenance = task["clip_provenance"]
            gold_path = (
                packet
                / "gold/owner-reviewed/reviewer-a"
                / f"{task['call_id']}.json"
            )
            if not gold_path.is_file():
                continue
            gold = json.loads(gold_path.read_text(encoding="utf-8"))
            clipped = _clip_prediction(
                prediction,
                start=float(provenance["source_start"]),
                end=float(provenance["source_end"]),
                source_id=str(task["source_id"]),
                call_id=str(task["call_id"]),
                audio_profile=asdict(
                    AudioInspector().inspect(packet / task["audio_file"])
                ),
            )
            metrics = evaluate_prediction(clipped, gold)
            errors, words = word_error_count(metrics)
            call_errors += errors
            call_words += words

            sa_wer = metrics.get("speaker_attributed_wer")
            if isinstance(sa_wer, (int, float)) and words:
                # The evaluator stores this ratio at four-decimal precision.
                sa_errors += round(float(sa_wer) * words)
                sa_words += words
            call_rows.append({"call_id": task["call_id"], "metrics": metrics})

        if not call_rows:
            continue
        total_errors += call_errors
        total_words += call_words
        matched_calls.append(
            {
                "id": audio.stem,
                "clip_count": len(call_rows),
                "reference_words": call_words,
                "word_accuracy": percent_accuracy(call_errors, call_words),
                "match_method": match_method,
            }
        )
        private_rows.append(
            {"id": audio.stem, "source_id": source_id, "clips": call_rows}
        )

    public_payload = {
        "metric_status": "private_owner_gold_exact_audio_subset",
        "evaluation_scope": (
            "Only exact file or decoded-PCM matches to calls with owner-reviewed Gold clips"
        ),
        "matched_audio_count": len(matched_calls),
        "unmatched_audio_count": len(audio_files) - len(matched_calls),
        "clips_evaluated": sum(int(row["clip_count"]) for row in matched_calls),
        "reference_words": total_words,
        "overall_word_accuracy": percent_accuracy(total_errors, total_words),
        "overall_wer": round(100 * total_errors / total_words, 2) if total_words else None,
        "speaker_attributed_word_accuracy": percent_accuracy(sa_errors, sa_words),
        "matched_calls": matched_calls,
        "unmatched_calls": [
            audio.stem
            for audio in audio_files
            if audio.stem not in {row["id"] for row in matched_calls}
        ],
        "previous_gold_reused": True,
        "additional_annotation_required": False,
        "unmatched_calls_policy": (
            "AI-draft regression only; excluded from owner-Gold accuracy"
        ),
        "gold_text_publicly_exposed": False,
        "production_claim_allowed": False,
    }
    private_payload = {**public_payload, "packet": str(packet), "calls": private_rows}

    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.private_output.write_text(
        json.dumps(private_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.public_output.parent.mkdir(parents=True, exist_ok=True)
    args.public_output.write_text(
        json.dumps(public_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(public_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
