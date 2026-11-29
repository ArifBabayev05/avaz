from __future__ import annotations

import copy
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path


MODEL_NAME = "nvidia/diar_streaming_sortformer_4spk-v2.1"
STRATEGY = "guarded_nvidia_streaming_sortformer_4spk_v2_1"
POSTPROCESSING_GUARD_STRATEGY = "turn_count_nonexpansion_guard_v1"
RECOVERY_GUARD_STRATEGY = (
    "same_speaker_set_turn_count_nonexpansion_recovery_v1"
)
EQUAL_TURN_RECOVERY_GUARD_STRATEGY = (
    "same_speaker_set_equal_turn_activity_extension_recovery_v1"
)
RECOVERY_STRATEGY = "guarded_sortformer_diarization_only_recovery_v1"


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def candidate_quality_signals(candidate: dict, duration_sec: float) -> dict:
    turns = list(candidate.get("diarization", {}).get("turns", []))
    by_speaker: dict[str, float] = defaultdict(float)
    intervals: list[tuple[float, float]] = []
    for turn in turns:
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        if end <= start:
            continue
        speaker = str(turn.get("speaker", "unknown"))
        by_speaker[speaker] += end - start
        intervals.append((start, end))
    ranked = sorted(by_speaker.values(), reverse=True)
    total_activity = sum(ranked)
    return {
        "speaker_count": len(ranked),
        "speech_coverage": round(
            _union_duration(intervals) / max(duration_sec, 1e-9), 4
        ),
        "second_speaker_activity_share": round(
            ranked[1] / max(total_activity, 1e-9) if len(ranked) >= 2 else 0.0,
            4,
        ),
    }


def _speaker_for_word(word: dict, turns: list[dict]) -> tuple[str, bool]:
    start = float(word.get("start", 0.0))
    end = float(word.get("end", start))
    scores: Counter[str] = Counter()
    for turn in turns:
        overlap = max(
            0.0,
            min(end, float(turn["end"])) - max(start, float(turn["start"])),
        )
        if overlap > 0:
            scores[str(turn["speaker"])] += overlap
    if not scores:
        midpoint = (start + end) / 2
        nearby = sorted(
            turns,
            key=lambda turn: min(
                abs(midpoint - float(turn["start"])),
                abs(midpoint - float(turn["end"])),
            ),
        )
        return (str(nearby[0]["speaker"]), True) if nearby else ("unknown", True)
    ranked = scores.most_common()
    ambiguous = len(ranked) > 1 and ranked[0][1] <= ranked[1][1] * 1.2
    return ranked[0][0], ambiguous


def _overlap_intervals(turns: list[dict]) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    for index, turn in enumerate(turns):
        for other in turns[index + 1 :]:
            if str(turn["speaker"]) == str(other["speaker"]):
                continue
            start = max(float(turn["start"]), float(other["start"]))
            end = min(float(turn["end"]), float(other["end"]))
            if end > start:
                raw.append((start, end))
    merged: list[list[float]] = []
    for start, end in sorted(raw):
        if not merged or start > merged[-1][1] + 0.08:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(round(start, 3), round(end, 3)) for start, end in merged]


def select_postprocessed_turns(
    primary_turns: list[dict], conservative_turns: list[dict]
) -> tuple[list[dict], dict]:
    """Use the overlap-sensitive timings only when they do not invent a new turn."""
    primary_speakers = {str(turn["speaker"]) for turn in primary_turns}
    conservative_speakers = {
        str(turn["speaker"]) for turn in conservative_turns
    }
    reasons: list[str] = []
    if len(primary_turns) > len(conservative_turns):
        reasons.append("primary_increases_turn_count")
    if primary_speakers != conservative_speakers:
        reasons.append("primary_changes_active_speakers")
    selected = "conservative" if reasons else "primary"
    turns = conservative_turns if reasons else primary_turns
    return copy.deepcopy(turns), {
        "strategy": POSTPROCESSING_GUARD_STRATEGY,
        "selected": selected,
        "primary_turn_count": len(primary_turns),
        "conservative_turn_count": len(conservative_turns),
        "primary_speaker_count": len(primary_speakers),
        "conservative_speaker_count": len(conservative_speakers),
        "rejection_reasons": reasons,
    }


def select_recovery_turns(
    recovery_turns: list[dict], established_turns: list[dict]
) -> tuple[list[dict], dict]:
    """Extend weak activity only without inventing a speaker or extra turn."""
    recovery_speakers = {str(turn["speaker"]) for turn in recovery_turns}
    established_speakers = {
        str(turn["speaker"]) for turn in established_turns
    }
    reasons: list[str] = []
    recovery_activity = sum(
        max(0.0, float(turn["end"]) - float(turn["start"]))
        for turn in recovery_turns
    )
    established_activity = sum(
        max(0.0, float(turn["end"]) - float(turn["start"]))
        for turn in established_turns
    )
    if not recovery_turns:
        reasons.append("recovery_has_no_turns")
    if len(recovery_turns) > len(established_turns):
        reasons.append("recovery_increases_turn_count")
    if recovery_speakers != established_speakers:
        reasons.append("recovery_changes_active_speakers")
    if recovery_activity <= established_activity + 1e-9:
        reasons.append("recovery_does_not_extend_activity")
    selected = "established" if reasons else "recovery"
    turns = established_turns if reasons else recovery_turns
    return copy.deepcopy(turns), {
        "strategy": RECOVERY_GUARD_STRATEGY,
        "selected": selected,
        "recovery_turn_count": len(recovery_turns),
        "established_turn_count": len(established_turns),
        "recovery_speaker_count": len(recovery_speakers),
        "established_speaker_count": len(established_speakers),
        "recovery_activity_sec": round(recovery_activity, 3),
        "established_activity_sec": round(established_activity, 3),
        "rejection_reasons": reasons,
    }


def select_equal_turn_recovery_turns(
    recovery_turns: list[dict], established_turns: list[dict]
) -> tuple[list[dict], dict]:
    """Accept a sensitive boundary extension only when turn topology is fixed."""
    recovery_speakers = {str(turn["speaker"]) for turn in recovery_turns}
    established_speakers = {
        str(turn["speaker"]) for turn in established_turns
    }
    recovery_activity = sum(
        max(0.0, float(turn["end"]) - float(turn["start"]))
        for turn in recovery_turns
    )
    established_activity = sum(
        max(0.0, float(turn["end"]) - float(turn["start"]))
        for turn in established_turns
    )
    reasons: list[str] = []
    if not recovery_turns:
        reasons.append("recovery_has_no_turns")
    if len(recovery_turns) != len(established_turns):
        reasons.append("recovery_changes_turn_count")
    if recovery_speakers != established_speakers:
        reasons.append("recovery_changes_active_speakers")
    if recovery_activity <= established_activity + 1e-9:
        reasons.append("recovery_does_not_extend_activity")
    selected = "established" if reasons else "recovery"
    turns = established_turns if reasons else recovery_turns
    return copy.deepcopy(turns), {
        "strategy": EQUAL_TURN_RECOVERY_GUARD_STRATEGY,
        "selected": selected,
        "recovery_turn_count": len(recovery_turns),
        "established_turn_count": len(established_turns),
        "recovery_speaker_count": len(recovery_speakers),
        "established_speaker_count": len(established_speakers),
        "recovery_activity_sec": round(recovery_activity, 3),
        "established_activity_sec": round(established_activity, 3),
        "rejection_reasons": reasons,
    }


def _candidate_role_mapping(segments: list[dict]) -> tuple[dict[str, str], dict]:
    role_activity: dict[str, Counter[str]] = defaultdict(Counter)
    for segment in segments:
        for word in segment.get("words", []):
            speaker = str(word.get("speaker", "unknown"))
            role = str(word.get("role", "unknown"))
            if speaker == "unknown" or role in {"", "unknown"}:
                continue
            duration = max(
                0.01,
                float(word.get("end", 0.0)) - float(word.get("start", 0.0)),
            )
            role_activity[speaker][role] += duration

    mapping: dict[str, str] = {}
    confidence: dict[str, float] = {}
    for speaker, scores in role_activity.items():
        role, activity = scores.most_common(1)[0]
        mapping[speaker] = role
        confidence[speaker] = round(activity / max(sum(scores.values()), 1e-9), 4)
    return mapping, confidence


def apply_guarded_candidate(
    result: dict,
    candidate: dict,
    *,
    duration_sec: float,
    min_speech_coverage: float = 0.5,
    min_second_speaker_share: float = 0.15,
) -> tuple[dict, dict]:
    """Apply only speaker timing; transcript tokens, timestamps and roles stay fixed."""
    signals = candidate_quality_signals(candidate, duration_sec)
    reasons: list[str] = []
    if signals["speaker_count"] < 2:
        reasons.append("fewer_than_two_active_speakers")
    if signals["speech_coverage"] < min_speech_coverage:
        reasons.append("insufficient_speech_coverage")
    if signals["second_speaker_activity_share"] < min_second_speaker_share:
        reasons.append("insufficient_second_speaker_activity")

    selection = {
        "strategy": "activity_coverage_guard_v1",
        "selected": "baseline" if reasons else "sortformer",
        "model": candidate.get("model", MODEL_NAME),
        "signals": signals,
        "thresholds": {
            "min_speech_coverage": min_speech_coverage,
            "min_second_speaker_activity_share": min_second_speaker_share,
        },
        "rejection_reasons": reasons,
    }
    postprocessing = candidate.get("postprocessing_selection")
    if isinstance(postprocessing, dict):
        selection["postprocessing"] = copy.deepcopy(postprocessing)
    recovery = candidate.get("recovery_diarization")
    upstream_recovery_selection = candidate.get(
        "recovery_postprocessing_selection"
    )
    strict_recovery: dict | None = None
    strict_recovery_selection: dict | None = None
    if (
        isinstance(recovery, dict)
        and isinstance(upstream_recovery_selection, dict)
        and upstream_recovery_selection.get("selected") == "recovery"
    ):
        strict_turns, strict_recovery_selection = (
            select_equal_turn_recovery_turns(
                list(recovery.get("turns", [])),
                list(candidate.get("diarization", {}).get("turns", [])),
            )
        )
        strict_recovery_selection["upstream"] = copy.deepcopy(
            upstream_recovery_selection
        )
        if strict_recovery_selection["selected"] == "recovery":
            strict_recovery = {
                **copy.deepcopy(recovery),
                "turns": strict_turns,
            }
    if reasons:
        if (
            strict_recovery is not None
            and strict_recovery_selection is not None
            and "insufficient_speech_coverage" not in reasons
        ):
            enhanced = copy.deepcopy(result)
            enhanced["diarization"] = {
                **strict_recovery,
                "strategy": RECOVERY_STRATEGY,
            }
            selection["selected"] = "sortformer_recovery"
            selection["recovery"] = strict_recovery_selection
            selection["speaker_attribution_preserved"] = True
            selection["assigned_word_count"] = 0
            selection["ambiguous_word_count"] = 0
            return enhanced, selection
        if strict_recovery_selection is not None:
            selection["recovery"] = strict_recovery_selection
        elif isinstance(upstream_recovery_selection, dict):
            selection["recovery"] = copy.deepcopy(
                upstream_recovery_selection
            )
        return copy.deepcopy(result), selection

    enhanced = copy.deepcopy(result)
    turns = list(candidate.get("diarization", {}).get("turns", []))
    overlap_intervals = [
        (float(start), float(end))
        for start, end in candidate.get("diarization", {}).get(
            "overlap_intervals", []
        )
    ]
    ambiguous_words = 0
    assigned_words = 0
    for segment in enhanced.get("transcript", {}).get("segments", []):
        segment_speakers: Counter[str] = Counter()
        segment_overlap = False
        for word in segment.get("words", []):
            speaker, ambiguous = _speaker_for_word(word, turns)
            word["speaker"] = speaker
            word["speaker_source"] = STRATEGY
            word["speaker_boundary_uncertain"] = ambiguous
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            word["overlap"] = any(
                min(end, right) - max(start, left) >= 0.02
                for left, right in overlap_intervals
            )
            segment_speakers[speaker] += max(end - start, 0.01)
            segment_overlap = segment_overlap or bool(word["overlap"])
            assigned_words += 1
            ambiguous_words += int(ambiguous)
        if segment_speakers:
            segment["speaker"] = segment_speakers.most_common(1)[0][0]
            segment["speaker_source"] = STRATEGY
        segment["overlap"] = segment_overlap

    mapping, mapping_confidence = _candidate_role_mapping(
        enhanced.get("transcript", {}).get("segments", [])
    )
    enhanced["role_mapping"] = mapping
    enhanced["diarization"] = {
        **copy.deepcopy(candidate.get("diarization", {})),
        "strategy": STRATEGY,
        "role_mapping_confidence": mapping_confidence,
    }
    if strict_recovery is not None and strict_recovery_selection is not None:
        enhanced["diarization"] = {
            **strict_recovery,
            "strategy": RECOVERY_STRATEGY,
            "role_mapping_confidence": mapping_confidence,
        }
        selection["selected"] = "sortformer_recovery"
        selection["recovery"] = strict_recovery_selection
        selection["recovery_speaker_attribution_preserved"] = True
    selection["assigned_word_count"] = assigned_words
    selection["ambiguous_word_count"] = ambiguous_words
    return enhanced, selection


class SortformerDiarizer:
    """Lazy NeMo wrapper so API-only processes do not import PyTorch/NeMo."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        onset: float = 0.45,
        offset: float = 0.45,
        conservative_onset: float = 0.55,
        conservative_offset: float = 0.45,
        recovery_onset: float = 0.35,
        recovery_offset: float = 0.25,
        min_duration_on: float = 0.0,
        min_duration_off: float = 0.08,
        max_speakers: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.onset = onset
        self.offset = offset
        self.conservative_onset = conservative_onset
        self.conservative_offset = conservative_offset
        self.recovery_onset = recovery_onset
        self.recovery_offset = recovery_offset
        self.min_duration_on = min_duration_on
        self.min_duration_off = min_duration_off
        self.max_speakers = max_speakers
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Sortformer model is missing: {self.model_path}")
        from nemo.collections.asr.models import SortformerEncLabelModel

        model = SortformerEncLabelModel.restore_from(
            restore_path=str(self.model_path), map_location="cpu", strict=False
        )
        model.eval()
        model.sortformer_modules.chunk_len = 340
        model.sortformer_modules.chunk_right_context = 40
        model.sortformer_modules.fifo_len = 40
        model.sortformer_modules.spkcache_update_period = 300
        self._model = model
        return model

    def __call__(self, audio_path: str | Path) -> dict:
        import torch
        from omegaconf import OmegaConf
        from nemo.collections.asr.parts.utils.vad_utils import (
            PostProcessingParams,
            ts_vad_post_processing,
        )

        with self._lock:
            model = self._load()
            started = time.time()
            with torch.inference_mode():
                _segments, predictions = model.diarize(
                    audio=[str(Path(audio_path))],
                    batch_size=1,
                    include_tensor_outputs=True,
                    verbose=False,
                )
            inference_sec = time.time() - started

        matrix = predictions[0].squeeze(dim=0)
        ranked_speakers = sorted(
            range(matrix.shape[-1]),
            key=lambda speaker_id: float(matrix[:, speaker_id].sum()),
            reverse=True,
        )[: self.max_speakers]

        def postprocess(onset: float, offset: float) -> list[dict]:
            params = OmegaConf.structured(PostProcessingParams())
            params.onset = onset
            params.offset = offset
            params.min_duration_on = self.min_duration_on
            params.min_duration_off = self.min_duration_off
            processed: list[dict] = []
            for speaker_id in sorted(ranked_speakers):
                timestamps = ts_vad_post_processing(
                    matrix[:, speaker_id],
                    cfg_vad_params=params,
                    unit_10ms_frame_count=8,
                    bypass_postprocessing=False,
                )
                processed.extend(
                    {
                        "start": round(float(start), 3),
                        "end": round(float(end), 3),
                        "speaker": f"speaker_{speaker_id}",
                    }
                    for start, end in timestamps.tolist()
                    if float(end) > float(start)
                )
            processed.sort(
                key=lambda turn: (turn["start"], turn["end"], turn["speaker"])
            )
            return processed

        primary_turns = postprocess(self.onset, self.offset)
        conservative_turns = postprocess(
            self.conservative_onset, self.conservative_offset
        )
        turns, postprocessing_selection = select_postprocessed_turns(
            primary_turns, conservative_turns
        )
        raw_recovery_turns = postprocess(
            self.recovery_onset, self.recovery_offset
        )
        recovery_turns, recovery_selection = select_recovery_turns(
            raw_recovery_turns, turns
        )
        postprocessing_selection["primary_thresholds"] = {
            "onset": self.onset,
            "offset": self.offset,
        }
        postprocessing_selection["conservative_thresholds"] = {
            "onset": self.conservative_onset,
            "offset": self.conservative_offset,
        }
        recovery_selection["recovery_thresholds"] = {
            "onset": self.recovery_onset,
            "offset": self.recovery_offset,
        }
        return {
            "schema_version": 1,
            "provider": "local/nvidia-nemo",
            "model": MODEL_NAME,
            "status": "completed",
            "inference_sec": round(inference_sec, 3),
            "postprocessing_selection": postprocessing_selection,
            "recovery_postprocessing_selection": recovery_selection,
            "recovery_diarization": {
                "turns": recovery_turns,
                "overlap_intervals": _overlap_intervals(recovery_turns),
                "speaker_count": len(
                    {turn["speaker"] for turn in recovery_turns}
                ),
                "strategy": RECOVERY_STRATEGY,
            },
            "diarization": {
                "turns": turns,
                "overlap_intervals": _overlap_intervals(turns),
                "speaker_count": len({turn["speaker"] for turn in turns}),
                "strategy": "nvidia_streaming_sortformer_4spk_v2_1",
            },
        }
