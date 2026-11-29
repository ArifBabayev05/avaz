from __future__ import annotations

import re
from collections import defaultdict

from .models import DiarizationResult, TranscriptPass, Word


OPERATOR_CUES: tuple[tuple[str, float], ...] = (
    ("buyurun", 3.0),
    ("çağrı mərkəzi", 4.0),
    ("zənginiz", 3.0),
    ("müraciətiniz", 2.5),
    ("müraciətinizi", 2.5),
    ("məlumat təqdim", 2.0),
    ("zəhmət olmasa", 1.4),
    ("xətdə gözləyin", 2.5),
    ("yönləndirirəm", 2.5),
    ("qeydiyyata al", 2.0),
    ("sizdən xahiş", 1.5),
    ("necə kömək", 3.0),
    ("adınıza bax", 3.0),
    ("öhdəliyiniz", 2.5),
    ("səbirli olun", 2.5),
    ("ödəniş edin", 1.8),
    ("müraciət edin", 2.0),
    ("məlumat verir", 1.8),
    ("başa düşdüm", 1.2),
)

IVR_CUES: tuple[str, ...] = (
    "danışıq qeydə alınır",
    "xidmət keyfiyyətinin artırılması",
    "operatora qoşulmaq üçün",
    "düyməsini basın",
    "menyudan seçin",
    "xətdə gözlədiyiniz üçün təşəkkür",
)


def _intersection(start: float, end: float, left: float, right: float) -> float:
    return max(0.0, min(end, right) - max(start, left))


def assign_speakers(transcript: TranscriptPass, diarization: DiarizationResult) -> None:
    """Assign words only when diarization supports one unambiguous speaker."""
    turns = diarization.turns
    overlap_intervals = diarization.overlap_intervals
    preserve_preassigned = bool(transcript.metadata.get("speaker_conditioned"))
    for word in transcript.words:
        duration = max(0.01, word.end - word.start)
        if word.speaker is not None and (
            diarization.strategy == "stereo_channels" or preserve_preassigned
        ):
            word.overlap = any(
                _intersection(word.start, word.end, start, end)
                >= min(0.04, duration / 2)
                for start, end in overlap_intervals
            )
            word.speaker_confidence = 1.0
            word.speaker_candidates = [word.speaker]
            word.attribution = (
                "channel_assigned"
                if diarization.strategy == "stereo_channels"
                else "speaker_conditioned"
            )
            continue
        scores: dict[int, float] = defaultdict(float)
        for turn in turns:
            if turn.end <= word.start:
                continue
            if turn.start >= word.end:
                break
            scores[turn.speaker] += _intersection(
                word.start, word.end, turn.start, turn.end
            )

        word.overlap = any(
            _intersection(word.start, word.end, start, end) >= min(0.04, duration / 2)
            for start, end in overlap_intervals
        )
        ranked = sorted(scores, key=lambda speaker: (-scores[speaker], speaker))
        word.speaker_candidates = ranked
        if word.overlap:
            word.speaker = None
            word.speaker_confidence = 0.0
            word.attribution = "ambiguous_overlap"
        elif ranked:
            word.speaker = ranked[0]
            total_support = sum(scores.values())
            word.speaker_confidence = round(
                scores[ranked[0]] / max(total_support, 1e-9), 4
            )
            word.attribution = "diarization_assigned"
        else:
            word.speaker = None
            word.speaker_confidence = 0.0
            word.attribution = "unassigned_gap"


def speaker_attribution_metrics(
    transcript: TranscriptPass,
) -> dict[str, int | float]:
    words = transcript.words
    total = len(words)
    ambiguous = sum(word.attribution == "ambiguous_overlap" for word in words)
    unassigned = sum(word.attribution == "unassigned_gap" for word in words)
    assigned = total - ambiguous - unassigned
    return {
        "total_words": total,
        "assigned_words": assigned,
        "ambiguous_overlap_words": ambiguous,
        "unassigned_words": unassigned,
        "reliable_attribution_ratio": round(assigned / max(total, 1), 4),
    }


def _speaker_text(transcript: TranscriptPass, speaker: int) -> str:
    return " ".join(
        word.text.strip().lower()
        for word in transcript.words
        if word.speaker == speaker and word.text.strip()
    )


def _operator_score(text: str, first_word_start: float, duration: float) -> float:
    normalized = re.sub(r"\s+", " ", text)
    cue_score = sum(weight * normalized.count(cue) for cue, weight in OPERATOR_CUES)
    # Agents normally introduce or answer the call early. This is only a tie-breaker;
    # strong lexical cues dominate it.
    early_bonus = 0.8 if first_word_start <= 8.0 else 0.0
    duration_bonus = min(duration / 180.0, 0.4)
    return cue_score + early_bonus + duration_bonus


def infer_roles(
    transcript: TranscriptPass,
    diarization: DiarizationResult,
    operator_name: str | None = None,
) -> tuple[dict[int, str], dict[int, float]]:
    """Infer operator/customer labels and attach them to transcript words."""
    assign_speakers(transcript, diarization)
    speaker_ids = sorted(diarization.speaker_durations_sec)
    if not speaker_ids:
        return {}, {}

    scores: dict[int, float] = {}
    for speaker in speaker_ids:
        speaker_words = [word for word in transcript.words if word.speaker == speaker]
        first_start = min((word.start for word in speaker_words), default=10_000.0)
        scores[speaker] = round(
            _operator_score(
                _speaker_text(transcript, speaker),
                first_start,
                diarization.speaker_durations_sec.get(speaker, 0.0),
            ),
            3,
        )

    operator_speaker = max(
        speaker_ids,
        key=lambda speaker: (
            scores[speaker],
            -min(
                (word.start for word in transcript.words if word.speaker == speaker),
                default=10_000.0,
            ),
        ),
    )
    role_mapping = {
        speaker: "operator" if speaker == operator_speaker else "customer"
        for speaker in speaker_ids
    }
    apply_role_mapping(transcript, role_mapping, operator_name)

    # IVR is a source, not a human speaker. Mark only strong phrase matches and
    # keep diarized speaker ids intact for auditability.
    for segment in transcript.segments:
        normalized = re.sub(r"\s+", " ", segment.text.lower())
        if any(cue in normalized for cue in IVR_CUES):
            for word in segment.words:
                word.role = "system"
    return role_mapping, scores


def apply_role_mapping(
    transcript: TranscriptPass,
    role_mapping: dict[int, str],
    operator_name: str | None = None,
) -> None:
    """Apply an audited speaker-role mapping while preserving detected IVR words."""
    for word in transcript.words:
        if word.speaker is None or word.role == "system":
            continue
        role = role_mapping.get(word.speaker, "unknown")
        word.role = operator_name if role == "operator" and operator_name else role


def role_confidence(scores: dict[int, float]) -> float:
    """Calibrated heuristic confidence for lexical operator-role attribution."""
    if len(scores) < 2:
        return 0.0
    ordered = sorted(scores.values(), reverse=True)
    top, runner_up = ordered[:2]
    margin = max(0.0, top - runner_up)
    lexical_strength = min(1.0, max(0.0, (top - 1.1) / 4.0))
    margin_strength = min(1.0, margin / 3.0)
    return round(min(1.0, 0.12 + 0.58 * lexical_strength + 0.30 * margin_strength), 3)
