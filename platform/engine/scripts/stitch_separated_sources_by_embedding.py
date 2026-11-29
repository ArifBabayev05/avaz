from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

import numpy as np

from azcall.voice_roles import LocalSpeakerEmbedder, interval_duration


def _subtract(
    intervals: list[tuple[float, float]],
    blockers: list[tuple[float, float]],
    *,
    padding: float = 0.1,
    max_duration: float = 30.0,
) -> list[tuple[float, float]]:
    clean: list[tuple[float, float]] = []
    budget = max_duration
    expanded = [
        (max(0.0, start - padding), end + padding) for start, end in blockers
    ]
    for start, end in sorted(intervals):
        remaining = [(start, end)]
        for left, right in expanded:
            updated: list[tuple[float, float]] = []
            for item_start, item_end in remaining:
                if right <= item_start or left >= item_end:
                    updated.append((item_start, item_end))
                else:
                    if left > item_start:
                        updated.append((item_start, min(item_end, left)))
                    if right < item_end:
                        updated.append((max(item_start, right), item_end))
            remaining = updated
        for item_start, item_end in remaining:
            if item_end - item_start < 0.6 or budget <= 0:
                continue
            accepted_end = min(item_end, item_start + budget)
            if accepted_end - item_start >= 0.6:
                clean.append((item_start, accepted_end))
                budget -= accepted_end - item_start
    return clean


def _overlap_intervals(prediction: dict) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for raw in prediction.get("diarization", {}).get("overlap_intervals", []):
        if isinstance(raw, dict):
            start, end = raw.get("start"), raw.get("end")
        else:
            try:
                start, end = raw
            except (TypeError, ValueError):
                continue
        try:
            parsed = (float(start), float(end))
        except (TypeError, ValueError):
            continue
        if parsed[1] > parsed[0]:
            result.append(parsed)
    return result


def _segments(prediction: dict) -> list[dict]:
    if isinstance(prediction.get("segments"), list):
        return prediction["segments"]
    return prediction.get("transcript", {}).get("segments", [])


def stitch(
    *,
    base_path: Path,
    audio_path: Path,
    overlap_path: Path,
    separation_manifest_path: Path,
    separation_dir: Path,
    asr_dir: Path,
    embedding_model: Path,
    output: Path,
) -> dict:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    overlap_prediction = json.loads(overlap_path.read_text(encoding="utf-8"))
    separation_manifest = json.loads(
        separation_manifest_path.read_text(encoding="utf-8")
    )
    blockers = _overlap_intervals(overlap_prediction)
    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for turn in base.get("diarization", {}).get("turns", []):
        speaker = str(turn.get("speaker"))
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        if end > start:
            by_speaker.setdefault(speaker, []).append((start, end))

    clean = {
        speaker: _subtract(intervals, blockers)
        for speaker, intervals in by_speaker.items()
    }
    enrollment_fallback_speakers: list[str] = []
    for speaker, intervals in by_speaker.items():
        if interval_duration(clean.get(speaker, [])) >= 0.6:
            continue
        fallback = _subtract(intervals, [])
        if interval_duration(fallback) >= 0.6:
            clean[speaker] = fallback
            enrollment_fallback_speakers.append(speaker)
    clean = {
        speaker: intervals
        for speaker, intervals in clean.items()
        if interval_duration(intervals) >= 0.6
    }
    if len(clean) < 2:
        result = {
            "schema_version": 1,
            "transcript": {"segments": []},
            "embedding_stitch": {
                "eligible": False,
                "reason": "insufficient_base_speaker_enrollment",
                "oracle_role_assignment": False,
                "oracle_overlap_boundaries": bool(
                    separation_manifest.get("oracle_chunk_boundaries")
                ),
                "production_eligible": False,
                "base_speakers": sorted(clean),
                "decisions": [],
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
    selected_speakers = sorted(
        clean,
        key=lambda speaker: interval_duration(clean[speaker]),
        reverse=True,
    )[:2]
    embedder = LocalSpeakerEmbedder(embedding_model, num_threads=4)
    base_embeddings = {
        speaker: embedder.embed_intervals(audio_path, clean[speaker])
        for speaker in selected_speakers
    }

    file_row = next(
        (
            row
            for row in separation_manifest["files"]
            if Path(row["audio_file"]).stem == audio_path.stem
        ),
        None,
    )
    if file_row is None:
        raise ValueError(f"No separation manifest entry for {audio_path.stem}")

    segments: list[dict] = []
    decisions: list[dict] = []
    for chunk_index, chunk in enumerate(file_row["chunks"], start=1):
        source_audio = [
            separation_dir
            / audio_path.stem
            / f"chunk_{chunk_index:02d}_source_{source_index}.wav"
            for source_index in (1, 2)
        ]
        source_embeddings = [embedder.embed_audio(path) for path in source_audio]
        scores = {
            (source_index, speaker): float(
                np.dot(source_embeddings[source_index], base_embeddings[speaker])
            )
            for source_index in range(2)
            for speaker in selected_speakers
        }
        assignment = max(
            itertools.permutations(selected_speakers, 2),
            key=lambda speakers: sum(
                scores[(source_index, speaker)]
                for source_index, speaker in enumerate(speakers)
            ),
        )
        alternatives = sorted(
            (
                sum(
                    scores[(source_index, speaker)]
                    for source_index, speaker in enumerate(speakers)
                ),
                speakers,
            )
            for speakers in itertools.permutations(selected_speakers, 2)
        )
        margin = alternatives[-1][0] - alternatives[-2][0]
        start_offset = float(chunk["start_sec"])
        decisions.append(
            {
                "chunk": chunk_index,
                "assignment": {
                    f"source_{source_index + 1}": speaker
                    for source_index, speaker in enumerate(assignment)
                },
                "assignment_margin": round(margin, 4),
                "similarities": {
                    f"source_{source_index + 1}_to_{speaker}": round(
                        scores[(source_index, speaker)], 4
                    )
                    for source_index in range(2)
                    for speaker in selected_speakers
                },
            }
        )
        for source_index, speaker in enumerate(assignment, start=1):
            prediction = json.loads(
                (
                    asr_dir
                    / f"chunk_{chunk_index:02d}_source_{source_index}.json"
                ).read_text(encoding="utf-8")
            )
            for raw_segment in _segments(prediction):
                segment = copy.deepcopy(raw_segment)
                segment["start"] = round(
                    start_offset + float(segment.get("start", 0.0)), 3
                )
                segment["end"] = round(
                    start_offset + float(segment.get("end", 0.0)), 3
                )
                segment["speaker"] = f"base_{speaker}"
                segment["role"] = f"speaker_{speaker}"
                for word in segment.get("words", []):
                    word["start"] = round(
                        start_offset + float(word.get("start", 0.0)), 3
                    )
                    word["end"] = round(
                        start_offset + float(word.get("end", 0.0)), 3
                    )
                    word["speaker"] = f"base_{speaker}"
                    word["role"] = f"speaker_{speaker}"
                    word["overlap"] = True
                segments.append(segment)
    segments.sort(key=lambda segment: (float(segment["start"]), str(segment["speaker"])))
    result = {
        "schema_version": 1,
        "transcript": {"segments": segments},
        "embedding_stitch": {
            "eligible": True,
            "oracle_role_assignment": False,
            "oracle_overlap_boundaries": bool(
                separation_manifest.get("oracle_chunk_boundaries")
            ),
            "production_eligible": False,
            "base_speakers": selected_speakers,
            "enrollment_fallback_speakers": enrollment_fallback_speakers,
            "decisions": decisions,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--separation-manifest", type=Path, required=True)
    parser.add_argument("--separation-dir", type=Path, required=True)
    parser.add_argument("--asr-dir", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = stitch(
        base_path=args.base,
        audio_path=args.audio,
        overlap_path=args.overlap,
        separation_manifest_path=args.separation_manifest,
        separation_dir=args.separation_dir,
        asr_dir=args.asr_dir,
        embedding_model=args.embedding_model,
        output=args.output,
    )
    print(json.dumps(result["embedding_stitch"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
