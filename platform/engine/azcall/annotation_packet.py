from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import wave
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .audio import AudioInspector, decode_audio
from .consensus import RoleConsensusReport, evaluate_role_consensus
from .disagreement import disagreement_regions


PREDICTION_FILE_PATTERN = re.compile(r"call_\d{2}\.json")
VERIFIED_ROLE_SOURCES = {"pbx_channel", "operator_voiceprint"}


def _speaker_index(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid speaker label: {value!r}")
    label = str(value).strip().lower()
    if label.startswith("speaker_"):
        label = label.removeprefix("speaker_")
    try:
        index = int(label)
    except ValueError as error:
        raise ValueError(f"Invalid speaker label: {value!r}") from error
    if index < 0:
        raise ValueError(f"Invalid speaker label: {value!r}")
    return index


def safe_model_name(value: str) -> str:
    name = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
        raise ValueError(
            "Model name must use 1-64 letters, digits, dot, dash or underscore"
        )
    return name


def load_prediction_sets(
    entries: list[tuple[str, Path]],
    *,
    minimum_prediction_sets: int = 2,
) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Load one or more result directories per model, keyed by source hash."""
    if minimum_prediction_sets <= 0:
        raise ValueError("Minimum prediction-set count must be positive")
    names: list[str] = []
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for name, directory in entries:
        name = safe_model_name(name)
        if name not in names:
            names.append(name)
        if not directory.is_dir():
            raise ValueError(f"Prediction directory does not exist: {directory}")
        files = sorted(
            path
            for path in directory.glob("call_*.json")
            if PREDICTION_FILE_PATTERN.fullmatch(path.name)
        )
        if not files:
            raise ValueError(f"Prediction directory has no call_*.json files: {directory}")
        for path in files:
            prediction = json.loads(path.read_text(encoding="utf-8"))
            source_id = str(prediction.get("source_id", ""))
            if not source_id:
                raise ValueError(f"Prediction has no source_id: {path}")
            if source_id in grouped[name]:
                raise ValueError(f"Duplicate source_id in model {name}: {source_id}")
            prediction["_packet_call_name"] = path.stem
            grouped[name][source_id] = prediction

    if len(names) < minimum_prediction_sets:
        raise ValueError(
            f"At least {minimum_prediction_sets} named prediction set(s) are required"
        )
    expected = set(grouped[names[0]])
    for name in names[1:]:
        actual = set(grouped[name])
        if actual != expected:
            missing = len(expected - actual)
            extra = len(actual - expected)
            raise ValueError(
                f"Prediction set {name} does not match the primary set "
                f"(missing={missing}, extra={extra})"
            )
    return names, grouped


def _packet_role_consensus(predictions: dict[str, dict]) -> RoleConsensusReport:
    """Fail closed when a representative packet has only one text anchor."""
    if len(predictions) >= 2:
        return evaluate_role_consensus(predictions)
    prediction = next(iter(predictions.values()))
    source_id = str(prediction.get("source_id", ""))
    if not source_id:
        raise ValueError("Prediction has no source_id")
    mapping = {
        str(_speaker_index(speaker)): str(role)
        for speaker, role in prediction.get("role_mapping", {}).items()
        if str(role) in {"operator", "customer"}
    }
    return RoleConsensusReport(
        decision="review_required",
        reasons=("INSUFFICIENT_ROLE_MODEL_AGREEMENT",),
        selected_role_mapping=mapping,
        metrics={
            "source_id": source_id,
            "model_count": 1,
            "agreeing_models": 1,
            "agreement_ratio": 1.0,
            "mean_agreeing_role_confidence": round(
                float(prediction.get("role_confidence", 0.0)), 4
            ),
            "mapping_variants": 1,
            "min_agreeing_models": 2,
            "min_mean_confidence": 0.75,
        },
    )


def role_identity(prediction: dict) -> dict[str, str | bool]:
    selected = str(prediction.get("selected_pass", ""))
    attempts = prediction.get("attempts", [])
    selected_attempt = next(
        (attempt for attempt in attempts if str(attempt.get("name", "")) == selected),
        attempts[-1] if attempts else {},
    )
    source = str(selected_attempt.get("role_source") or "unverified")
    return {"verified": source in VERIFIED_ROLE_SOURCES, "source": source}


def _candidate_segments(prediction: dict) -> list[dict]:
    operator_name = str(prediction.get("operator_name") or "").strip().lower()
    identity = role_identity(prediction)
    role_mapping = {
        str(speaker): str(role).strip().lower()
        for speaker, role in prediction.get("role_mapping", {}).items()
    }
    result: list[dict] = []
    for segment in prediction.get("transcript", {}).get("segments", []):
        raw_words = segment.get("words", [])
        if not raw_words:
            text = str(segment.get("text", "")).strip()
            if text:
                result.append(
                    {
                        "start": round(float(segment.get("start", 0.0)), 3),
                        "end": round(float(segment.get("end", 0.0)), 3),
                        "role": "unknown",
                        "text": text,
                    }
                )
            continue

        runs: list[dict] = []
        for word in raw_words:
            text = str(word.get("text", "")).strip()
            if not text:
                continue
            role = str(word.get("role") or "").strip().lower()
            if operator_name and role == operator_name:
                role = "operator"
            speaker = word.get("speaker")
            if role != "system" and identity["verified"]:
                mapped = role_mapping.get(str(speaker)) if speaker is not None else None
                role = role if role in {"operator", "customer"} else mapped or "unknown"
            elif role != "system" and speaker is not None:
                role = f"speaker_{_speaker_index(speaker)}"
            elif role != "system":
                role = "unknown"
            if role not in {
                "operator",
                "customer",
                "system",
                "unknown",
                "speaker_0",
                "speaker_1",
            }:
                role = "unknown"
            start = round(float(word.get("start", segment.get("start", 0.0))), 3)
            end = round(float(word.get("end", segment.get("end", start))), 3)
            if runs and runs[-1]["role"] == role and start - runs[-1]["end"] <= 1.0:
                runs[-1]["end"] = end
                runs[-1]["words"].append(text)
            else:
                runs.append({"start": start, "end": end, "role": role, "words": [text]})
        result.extend(
            {
                "start": run["start"],
                "end": run["end"],
                "role": run["role"],
                "text": " ".join(run["words"]),
            }
            for run in runs
        )
    return result


def _review_rows(prediction: dict, role_mapping: dict[str, str]) -> list[dict]:
    turns = sorted(
        prediction.get("diarization", {}).get("turns", []),
        key=lambda item: (float(item.get("start", 0.0)), float(item.get("end", 0.0))),
    )
    rows: list[dict] = []
    for index, turn in enumerate(turns):
        start = float(turn["start"])
        end = float(turn["end"])
        speaker = str(_speaker_index(turn["speaker"]))
        overlap = any(
            other_index != index
            and _speaker_index(other["speaker"])
            != _speaker_index(turn["speaker"])
            and min(end, float(other["end"]))
            > max(start, float(other["start"]))
            for other_index, other in enumerate(turns)
        )
        rows.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": speaker,
                "suggested_role": role_mapping.get(speaker, "unknown"),
                "text": "",
                "overlap": overlap,
                "unintelligible": False,
            }
        )
    return rows


def _content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _expanded_clip_interval(
    region: dict,
    audio_duration_sec: float,
    *,
    context_sec: float,
    minimum_clip_sec: float,
) -> tuple[float, float]:
    start = max(0.0, float(region["start"]) - context_sec)
    end = min(audio_duration_sec, float(region["end"]) + context_sec)
    missing = max(0.0, minimum_clip_sec - (end - start))
    start = max(0.0, start - missing / 2)
    end = min(audio_duration_sec, end + missing / 2)
    if end - start < minimum_clip_sec:
        if start == 0.0:
            end = min(audio_duration_sec, minimum_clip_sec)
        elif end == audio_duration_sec:
            start = max(0.0, end - minimum_clip_sec)
    return round(start, 3), round(end, 3)


def _clip_prediction(
    prediction: dict,
    *,
    start: float,
    end: float,
    source_id: str,
    call_id: str,
    audio_profile: dict | None = None,
) -> dict:
    clipped = copy.deepcopy(prediction)
    clipped.pop("_packet_call_name", None)
    duration = end - start
    clipped["call_id"] = call_id
    clipped["source_id"] = source_id
    role_mapping: dict[str, str] = {}
    ignored_role_mapping_keys: list[str] = []
    for speaker, role in (prediction.get("role_mapping") or {}).items():
        try:
            speaker_index = _speaker_index(speaker)
        except ValueError:
            # Some providers expose semantic aliases such as ``agent`` and
            # ``customer`` alongside numeric diarization speakers. They are
            # not a usable speaker map for timestamp clipping, but they must
            # not make an otherwise valid transcript unclippable.
            ignored_role_mapping_keys.append(str(speaker))
            continue
        role_mapping[str(speaker_index)] = str(role)
    clipped["role_mapping"] = role_mapping
    if ignored_role_mapping_keys:
        clipped.setdefault("clip_provenance", {})[
            "ignored_non_speaker_role_mapping_keys"
        ] = sorted(ignored_role_mapping_keys)
    if audio_profile is not None:
        clipped["audio"] = copy.deepcopy(audio_profile)
    clipped.setdefault("audio", {})["path"] = f"packet://{call_id}"
    clipped["audio"]["duration_sec"] = round(duration, 3)

    transcript = clipped.setdefault("transcript", {})
    segments: list[dict] = []
    for segment in prediction.get("transcript", {}).get("segments", []):
        words: list[dict] = []
        for word in segment.get("words", []):
            word_start = float(word.get("start", 0.0))
            word_end = max(word_start, float(word.get("end", word_start)))
            if min(end, word_end) <= max(start, word_start):
                continue
            item = copy.deepcopy(word)
            item["start"] = round(max(start, word_start) - start, 3)
            item["end"] = round(min(end, word_end) - start, 3)
            words.append(item)
        if not words:
            continue
        item = copy.deepcopy(segment)
        item["start"] = min(word["start"] for word in words)
        item["end"] = max(word["end"] for word in words)
        item["text"] = " ".join(
            str(word.get("text", "")).strip() for word in words
        ).strip()
        item["words"] = words
        segments.append(item)
    transcript["segments"] = segments
    transcript["text"] = " ".join(
        str(segment.get("text", "")).strip()
        for segment in segments
        if str(segment.get("text", "")).strip()
    )
    transcript["audio_duration_sec"] = round(duration, 3)
    transcript["speech_duration_sec"] = round(
        sum(max(0.0, float(item["end"]) - float(item["start"])) for item in segments),
        3,
    )
    transcript.setdefault("metadata", {})["targeted_clip"] = True

    source_diarization = prediction.get("diarization") or {}
    diarization = copy.deepcopy(source_diarization)
    clipped["diarization"] = diarization
    turns: list[dict] = []
    for turn in source_diarization.get("turns", []):
        turn_start = float(turn["start"])
        turn_end = float(turn["end"])
        if min(end, turn_end) <= max(start, turn_start):
            continue
        turns.append(
            {
                "start": round(max(start, turn_start) - start, 3),
                "end": round(min(end, turn_end) - start, 3),
                "speaker": _speaker_index(turn["speaker"]),
            }
        )
    diarization["turns"] = turns
    speaker_durations: dict[str, float] = defaultdict(float)
    for turn in turns:
        speaker_durations[str(turn["speaker"])] += turn["end"] - turn["start"]
    diarization["speaker_durations_sec"] = {
        speaker: round(value, 3) for speaker, value in speaker_durations.items()
    }
    overlap_intervals: list[list[float]] = []
    for interval in source_diarization.get("overlap_intervals", []):
        overlap_start = float(interval[0])
        overlap_end = float(interval[1])
        if min(end, overlap_end) <= max(start, overlap_start):
            continue
        overlap_intervals.append(
            [
                round(max(start, overlap_start) - start, 3),
                round(min(end, overlap_end) - start, 3),
            ]
        )
    diarization["overlap_intervals"] = overlap_intervals
    diarization["overlap_duration_sec"] = round(
        sum(interval[1] - interval[0] for interval in overlap_intervals), 3
    )
    clipping_notes = dict(clipped.get("clip_provenance") or {})
    clipped["clip_provenance"] = {
        "source_id": str(prediction["source_id"]),
        "start": round(start, 3),
        "end": round(end, 3),
        **clipping_notes,
    }
    return clipped


def _write_pcm16_clip(
    source_audio: Path,
    destination: Path,
    *,
    start: float,
    end: float,
) -> None:
    decoded = decode_audio(source_audio)
    first = max(0, int(round(start * decoded.sample_rate)))
    last = min(decoded.samples.shape[0], int(round(end * decoded.sample_rate)))
    if last <= first:
        raise ValueError("Targeted clip contains no audio samples")
    samples = decoded.samples[first:last].astype("<i2", copy=False)
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(decoded.channels)
        output.setsampwidth(2)
        output.setframerate(decoded.sample_rate)
        output.writeframes(samples.tobytes(order="C"))


def _select_target_regions(
    names: list[str],
    grouped: dict[str, dict[str, dict]],
    *,
    clip_count: int,
    max_clips_per_call: int,
) -> list[dict]:
    if clip_count <= 0:
        raise ValueError("Targeted clip count must be positive")
    if max_clips_per_call <= 0:
        raise ValueError("Maximum clips per call must be positive")
    source_ids = sorted(
        grouped[names[0]],
        key=lambda source: grouped[names[0]][source]["_packet_call_name"],
    )
    candidates: list[dict] = []
    by_source: dict[str, list[dict]] = {}
    for source_id in source_ids:
        predictions = {name: grouped[name][source_id] for name in names}
        primary = predictions[names[0]]
        regions = disagreement_regions(
            predictions,
            audio_duration_sec=float(primary["audio"]["duration_sec"]),
            max_regions=64,
        )
        ranked = sorted(
            ({**region, "original_source_id": source_id} for region in regions),
            key=lambda item: (-float(item["priority_score"]), float(item["start"])),
        )
        by_source[source_id] = ranked
        candidates.extend(ranked)

    selected: list[dict] = []
    selected_keys: set[tuple[str, float, float]] = set()
    per_source: dict[str, int] = defaultdict(int)

    def add(region: dict) -> None:
        key = (
            str(region["original_source_id"]),
            float(region["start"]),
            float(region["end"]),
        )
        if key in selected_keys:
            return
        source_id = key[0]
        if per_source[source_id] >= max_clips_per_call:
            return
        selected.append(region)
        selected_keys.add(key)
        per_source[source_id] += 1

    if clip_count >= len(source_ids):
        for source_id in source_ids:
            if by_source[source_id]:
                add(by_source[source_id][0])
    for region in sorted(
        candidates,
        key=lambda item: (
            -float(item["priority_score"]),
            str(item["original_source_id"]),
            float(item["start"]),
        ),
    ):
        if len(selected) >= clip_count:
            break
        add(region)
    if len(selected) != clip_count:
        raise ValueError(
            f"Only {len(selected)} eligible disagreement clips are available; "
            f"requested {clip_count}"
        )
    return sorted(
        selected,
        key=lambda item: (
            -float(item["priority_score"]),
            str(item["original_source_id"]),
            float(item["start"]),
        ),
    )


def _merged_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _interval_coverage(
    intervals: list[tuple[float, float]], start: float, end: float
) -> float:
    return sum(
        max(0.0, min(end, interval_end) - max(start, interval_start))
        for interval_start, interval_end in intervals
    )


def _load_excluded_intervals(packet_dirs: list[Path]) -> dict[str, list[tuple[float, float]]]:
    excluded: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for packet_dir in packet_dirs:
        manifest_path = packet_dir / "tasks.json"
        if not manifest_path.is_file():
            raise ValueError(f"Excluded packet has no tasks.json: {packet_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for call in manifest.get("calls", []):
            provenance = call.get("clip_provenance", {})
            source_id = str(provenance.get("original_source_id", ""))
            if not source_id:
                continue
            start = float(provenance.get("source_start", 0.0))
            end = float(provenance.get("source_end", start))
            if end > start:
                excluded[source_id].append((start, end))
    return {
        source_id: _merged_intervals(intervals)
        for source_id, intervals in excluded.items()
    }


def _load_excluded_source_ids(packet_dirs: list[Path]) -> set[str]:
    source_ids: set[str] = set()
    for packet_dir in packet_dirs:
        manifest_path = packet_dir / "tasks.json"
        if not manifest_path.is_file():
            raise ValueError(f"Excluded packet has no tasks.json: {packet_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for call in manifest.get("calls", []):
            source_id = str(
                call.get("clip_provenance", {}).get("original_source_id", "")
            )
            if source_id:
                source_ids.add(source_id)
    return source_ids


def _representative_candidates(
    prediction: dict,
    *,
    source_id: str,
    clip_duration_sec: float,
    minimum_speech_ratio: float,
    excluded_intervals: list[tuple[float, float]],
) -> list[dict]:
    audio_duration = float(prediction.get("audio", {}).get("duration_sec", 0.0))
    if audio_duration <= 0:
        return []
    duration = min(clip_duration_sec, audio_duration)
    turns = prediction.get("diarization", {}).get("turns", [])
    speech_intervals = _merged_intervals(
        [
            (float(turn.get("start", 0.0)), float(turn.get("end", 0.0)))
            for turn in turns
        ]
    )
    stride = max(0.5, duration / 4)
    last_start = max(0.0, audio_duration - duration)
    starts = [0.0]
    cursor = stride
    while cursor < last_start:
        starts.append(cursor)
        cursor += stride
    if last_start > 0:
        starts.append(last_start)

    candidates: list[dict] = []
    seen: set[tuple[float, float]] = set()
    for raw_start in starts:
        start = round(min(raw_start, last_start), 3)
        end = round(min(audio_duration, start + duration), 3)
        key = (start, end)
        if key in seen:
            continue
        seen.add(key)
        if _interval_coverage(excluded_intervals, start, end) > 0:
            continue
        speech_duration = _interval_coverage(speech_intervals, start, end)
        speech_ratio = speech_duration / max(0.001, end - start)
        if speech_ratio < minimum_speech_ratio:
            continue
        candidates.append(
            {
                "original_source_id": source_id,
                "start": start,
                "end": end,
                "speech_ratio": round(speech_ratio, 4),
                "selection_basis": "diarized_speech_time_only",
            }
        )
    return candidates


def _select_representative_regions(
    names: list[str],
    grouped: dict[str, dict[str, dict]],
    *,
    clip_count: int,
    max_clips_per_call: int,
    clip_duration_sec: float,
    minimum_speech_ratio: float,
    excluded_intervals: dict[str, list[tuple[float, float]]],
    excluded_source_ids: set[str] | None = None,
) -> list[dict]:
    if clip_count <= 0 or max_clips_per_call <= 0 or clip_duration_sec <= 0:
        raise ValueError("Representative clip settings must be positive")
    if not 0 <= minimum_speech_ratio <= 1:
        raise ValueError("Minimum speech ratio must be between zero and one")
    source_ids = sorted(
        (
            source_id
            for source_id in grouped[names[0]]
            if source_id not in (excluded_source_ids or set())
        ),
        key=lambda source: grouped[names[0]][source]["_packet_call_name"],
    )
    if not source_ids:
        raise ValueError("No source calls remain after source-level exclusion")
    by_source = {
        source_id: _representative_candidates(
            grouped[names[0]][source_id],
            source_id=source_id,
            clip_duration_sec=clip_duration_sec,
            minimum_speech_ratio=minimum_speech_ratio,
            excluded_intervals=excluded_intervals.get(source_id, []),
        )
        for source_id in source_ids
    }
    missing = [source_id for source_id, candidates in by_source.items() if not candidates]
    if missing:
        raise ValueError(
            f"No eligible representative speech interval for {len(missing)} source(s)"
        )

    weights = {
        source_id: float(grouped[names[0]][source_id]["audio"]["duration_sec"])
        for source_id in source_ids
    }
    allocations = {source_id: 1 for source_id in source_ids}
    if clip_count < len(source_ids):
        allocations = {source_id: 0 for source_id in source_ids}
    while sum(allocations.values()) < clip_count:
        eligible = [
            source_id
            for source_id in source_ids
            if allocations[source_id]
            < min(max_clips_per_call, len(by_source[source_id]))
        ]
        if not eligible:
            break
        source_id = min(
            eligible,
            key=lambda item: (
                allocations[item] / max(0.001, weights[item]),
                grouped[names[0]][item]["_packet_call_name"],
            ),
        )
        allocations[source_id] += 1
    if sum(allocations.values()) != clip_count:
        raise ValueError(
            f"Only {sum(allocations.values())} non-overlapping representative clips "
            f"are available; requested {clip_count}"
        )

    selected: list[dict] = []
    for source_id in source_ids:
        candidates = by_source[source_id]
        wanted = allocations[source_id]
        duration = weights[source_id]
        chosen: list[dict] = []
        for slot in range(wanted):
            target = duration * (slot + 0.5) / wanted
            viable = [
                candidate
                for candidate in candidates
                if all(
                    min(float(candidate["end"]), float(other["end"]))
                    <= max(float(candidate["start"]), float(other["start"]))
                    for other in chosen
                )
            ]
            if not viable:
                break
            chosen.append(
                min(
                    viable,
                    key=lambda item: (
                        abs((float(item["start"]) + float(item["end"])) / 2 - target),
                        -float(item["speech_ratio"]),
                        float(item["start"]),
                    ),
                )
            )
        if len(chosen) != wanted:
            raise ValueError(
                f"Only {len(chosen)} non-overlapping representative clips are "
                f"available for {grouped[names[0]][source_id]['_packet_call_name']}; "
                f"requested {wanted}"
            )
        selected.extend(chosen)
    return sorted(
        selected,
        key=lambda item: (
            str(item["original_source_id"]),
            float(item["start"]),
        ),
    )


def _create_clipped_annotation_packet(
    names: list[str],
    grouped: dict[str, dict[str, dict]],
    output_dir: Path,
    *,
    selected: list[dict],
    context_sec: float,
    minimum_clip_sec: float,
    selection: dict,
    representative: bool,
    overwrite: bool,
) -> dict:
    if output_dir.exists():
        if not overwrite:
            raise ValueError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    audio_dir = output_dir / "audio"
    gold_dir = output_dir / "gold"
    predictions_dir = output_dir / "predictions"
    audio_dir.mkdir(parents=True)
    gold_dir.mkdir()
    predictions_dir.mkdir()
    for name in names:
        (predictions_dir / name).mkdir()

    calls: list[dict] = []
    for index, region in enumerate(selected, start=1):
        original_source_id = str(region["original_source_id"])
        predictions = {name: grouped[name][original_source_id] for name in names}
        primary = predictions[names[0]]
        source_audio = Path(str(primary.get("audio", {}).get("path", "")))
        if not source_audio.is_file():
            raise ValueError(f"Source audio is unavailable for clipped call {index}")
        audio_duration = float(primary["audio"]["duration_sec"])
        start, end = _expanded_clip_interval(
            region,
            audio_duration,
            context_sec=context_sec,
            minimum_clip_sec=minimum_clip_sec,
        )
        call_id = f"call_{index:02d}"
        audio_name = f"{call_id}.wav"
        audio_path = audio_dir / audio_name
        _write_pcm16_clip(source_audio, audio_path, start=start, end=end)
        source_id = _content_id(audio_path)
        clip_audio_profile = asdict(AudioInspector().inspect(audio_path))

        clipped_predictions = {
            name: _clip_prediction(
                prediction,
                start=start,
                end=end,
                source_id=source_id,
                call_id=call_id,
                audio_profile=clip_audio_profile,
            )
            for name, prediction in predictions.items()
        }
        prediction_files: dict[str, str] = {}
        for name, prediction in clipped_predictions.items():
            relative_prediction = f"predictions/{name}/{call_id}.json"
            (output_dir / relative_prediction).write_text(
                json.dumps(prediction, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            prediction_files[name] = relative_prediction

        role_report = _packet_role_consensus(clipped_predictions)
        identity = role_identity(clipped_predictions[names[0]])
        clip_duration = round(end - start, 3)
        focus_start = round(max(0.0, float(region["start"]) - start), 3)
        focus_end = round(min(clip_duration, float(region["end"]) - start), 3)
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": f"audio/{audio_name}",
                "audio_duration_sec": clip_duration,
                "prediction_files": prediction_files,
                "role_consensus": role_report.to_dict(),
                "role_identity": identity,
                "review_rows": _review_rows(
                    clipped_predictions[names[0]],
                    role_report.selected_role_mapping if identity["verified"] else {},
                ),
                "candidates": {
                    name: _candidate_segments(prediction)
                    for name, prediction in clipped_predictions.items()
                },
                "priority_regions": [
                    {
                        **{
                            key: value
                            for key, value in region.items()
                            if key != "original_source_id"
                        },
                        "start": focus_start,
                        "end": focus_end,
                        "duration_sec": round(focus_end - focus_start, 3),
                    }
                ],
                "clip_provenance": {
                    "original_source_id": original_source_id,
                    "source_start": start,
                    "source_end": end,
                },
            }
        )

    manifest = {
        "schema_version": 1,
        "private": True,
        "targeted": True,
        "representative": representative,
        "contains_audio": True,
        "contains_transcript_pii": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection": selection,
        "model_names": names,
        "call_count": len(calls),
        "audio_duration_sec": round(
            sum(call["audio_duration_sec"] for call in calls), 3
        ),
        "calls": calls,
    }
    (output_dir / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def create_targeted_annotation_packet(
    entries: list[tuple[str, Path]],
    output_dir: Path,
    *,
    clip_count: int = 30,
    max_clips_per_call: int = 4,
    context_sec: float = 0.5,
    minimum_clip_sec: float = 3.0,
    overwrite: bool = False,
) -> dict:
    names, grouped = load_prediction_sets(entries)
    if context_sec < 0 or minimum_clip_sec <= 0:
        raise ValueError("Clip context must be non-negative and minimum duration positive")
    selected = _select_target_regions(
        names,
        grouped,
        clip_count=clip_count,
        max_clips_per_call=max_clips_per_call,
    )
    return _create_clipped_annotation_packet(
        names,
        grouped,
        output_dir,
        selected=selected,
        context_sec=context_sec,
        minimum_clip_sec=minimum_clip_sec,
        selection={
            "strategy": "cross_model_disagreement_v1",
            "clip_count": clip_count,
            "max_clips_per_call": max_clips_per_call,
            "context_sec": context_sec,
            "minimum_clip_sec": minimum_clip_sec,
        },
        representative=False,
        overwrite=overwrite,
    )


def create_representative_annotation_packet(
    entries: list[tuple[str, Path]],
    output_dir: Path,
    *,
    clip_count: int = 30,
    max_clips_per_call: int = 6,
    clip_duration_sec: float = 12.0,
    minimum_speech_ratio: float = 0.45,
    exclude_packet_dirs: list[Path] | None = None,
    exclude_source_packet_dirs: list[Path] | None = None,
    overwrite: bool = False,
) -> dict:
    names, grouped = load_prediction_sets(entries, minimum_prediction_sets=1)
    excluded = _load_excluded_intervals(exclude_packet_dirs or [])
    excluded_source_ids = _load_excluded_source_ids(
        exclude_source_packet_dirs or []
    )
    available_source_ids = set(grouped[names[0]])
    excluded_available_source_ids = excluded_source_ids & available_source_ids
    selected = _select_representative_regions(
        names,
        grouped,
        clip_count=clip_count,
        max_clips_per_call=max_clips_per_call,
        clip_duration_sec=clip_duration_sec,
        minimum_speech_ratio=minimum_speech_ratio,
        excluded_intervals=excluded,
        excluded_source_ids=excluded_source_ids,
    )
    return _create_clipped_annotation_packet(
        names,
        grouped,
        output_dir,
        selected=selected,
        context_sec=0.0,
        minimum_clip_sec=clip_duration_sec,
        selection={
            "strategy": "representative_speech_time_v1",
            "selection_uses_stt_text": False,
            "clip_count": clip_count,
            "max_clips_per_call": max_clips_per_call,
            "clip_duration_sec": clip_duration_sec,
            "minimum_speech_ratio": minimum_speech_ratio,
            "excluded_packet_count": len(exclude_packet_dirs or []),
            "excluded_source_packet_count": len(
                exclude_source_packet_dirs or []
            ),
            "excluded_original_source_count": len(excluded_source_ids),
            "excluded_available_source_count": len(
                excluded_available_source_ids
            ),
            "eligible_original_source_count": len(
                available_source_ids - excluded_source_ids
            ),
        },
        representative=True,
        overwrite=overwrite,
    )


def create_annotation_packet(
    entries: list[tuple[str, Path]],
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict:
    names, grouped = load_prediction_sets(entries)
    if output_dir.exists():
        if not overwrite:
            raise ValueError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    audio_dir = output_dir / "audio"
    gold_dir = output_dir / "gold"
    predictions_dir = output_dir / "predictions"
    audio_dir.mkdir(parents=True)
    gold_dir.mkdir()
    predictions_dir.mkdir()
    for name in names:
        (predictions_dir / name).mkdir()

    calls: list[dict] = []
    source_ids = sorted(
        grouped[names[0]],
        key=lambda source: grouped[names[0]][source]["_packet_call_name"],
    )
    for index, source_id in enumerate(source_ids, start=1):
        predictions = {name: grouped[name][source_id] for name in names}
        primary = predictions[names[0]]
        audio_path = Path(str(primary.get("audio", {}).get("path", "")))
        if not audio_path.is_file():
            raise ValueError(f"Source audio is unavailable for call {index}")
        call_id = f"call_{index:02d}"
        audio_name = f"{call_id}{audio_path.suffix.lower() or '.audio'}"
        shutil.copy2(audio_path, audio_dir / audio_name)

        prediction_files: dict[str, str] = {}
        for name, prediction in predictions.items():
            private_copy = json.loads(json.dumps(prediction, ensure_ascii=False))
            private_copy.pop("_packet_call_name", None)
            private_copy.setdefault("audio", {})["path"] = f"packet://{call_id}"
            relative_prediction = f"predictions/{name}/{call_id}.json"
            (output_dir / relative_prediction).write_text(
                json.dumps(private_copy, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            prediction_files[name] = relative_prediction

        role_report = evaluate_role_consensus(predictions)
        identity = role_identity(primary)
        duration = float(primary.get("audio", {}).get("duration_sec", 0.0))
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": f"audio/{audio_name}",
                "audio_duration_sec": round(duration, 3),
                "prediction_files": prediction_files,
                "role_consensus": role_report.to_dict(),
                "role_identity": identity,
                "review_rows": _review_rows(
                    primary,
                    role_report.selected_role_mapping if identity["verified"] else {},
                ),
                "candidates": {
                    name: _candidate_segments(prediction)
                    for name, prediction in predictions.items()
                },
                "priority_regions": disagreement_regions(
                    predictions,
                    audio_duration_sec=duration,
                    include_text=False,
                ),
            }
        )

    manifest = {
        "schema_version": 1,
        "private": True,
        "contains_audio": True,
        "contains_transcript_pii": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_names": names,
        "call_count": len(calls),
        "audio_duration_sec": round(
            sum(call["audio_duration_sec"] for call in calls), 3
        ),
        "calls": calls,
    }
    (output_dir / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
