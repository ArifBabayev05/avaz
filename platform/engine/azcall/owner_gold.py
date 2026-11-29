from __future__ import annotations

import copy
import re

from .evaluation import normalized_words, validate_gold


ROLE_LABEL_PATTERN = re.compile(
    r"(?im)^\s*(müştəri|musteri|customer|operator|opeator|sistem|system)\s*:\s*"
)
NOTE_PATTERN = re.compile(r"(?im)^\s*(?:note|qeyd)\s*:\s*(.+?)\s*$")
INLINE_META_NOTE_PATTERN = re.compile(
    r"(?iu)\(([^)]*(?:ignore|robot\s+səs|overlap|qeyd)[^)]*)\)"
)
OVERLAP_SPEECH_PATTERN = re.compile(
    r"(?iu)(?:müştəri|musteri|customer|operator|opeator|sistem|system)"
    r"\s+(.+?)\s+deyir\b"
)
ROLE_ALIASES = {
    "müştəri": "customer",
    "musteri": "customer",
    "customer": "customer",
    "operator": "operator",
    "opeator": "operator",
    "sistem": "system",
    "system": "system",
}


def _role_from_label(label: str) -> str:
    return ROLE_ALIASES[label.strip().casefold()]


def _extract_notes(text: str) -> tuple[str, list[str], bool]:
    notes = [match.group(1).strip() for match in NOTE_PATTERN.finditer(text)]
    clean = NOTE_PATTERN.sub("", text)
    inline_notes = [
        match.group(1).strip() for match in INLINE_META_NOTE_PATTERN.finditer(clean)
    ]
    notes.extend(inline_notes)
    clean = INLINE_META_NOTE_PATTERN.sub("", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    ignored = any("ignore" in note.casefold() for note in notes)
    return clean, notes, ignored


def _role_chunks(text: str, default_role: str) -> list[tuple[str, str]]:
    matches = list(ROLE_LABEL_PATTERN.finditer(text))
    if not matches:
        return [(default_role, text.strip())] if text.strip() else []
    chunks: list[tuple[str, str]] = []
    leading = text[: matches[0].start()].strip()
    if leading:
        chunks.append((default_role, leading))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[match.end() : end].strip()
        if value:
            chunks.append((_role_from_label(match.group(1)), value))
    return chunks


def _note_speech(note: str) -> tuple[str, str] | None:
    role_match = ROLE_LABEL_PATTERN.search(note.replace("\n", ""))
    if role_match is None:
        inline_role = re.search(
            r"(?iu)\b(müştəri|musteri|customer|operator|opeator|sistem|system)\b",
            note,
        )
        if inline_role is None:
            return None
        role = _role_from_label(inline_role.group(1))
    else:
        role = _role_from_label(role_match.group(1))
    speech = OVERLAP_SPEECH_PATTERN.search(note)
    if speech is None:
        return None
    value = speech.group(1).strip(" ()[]{}.,;:-")
    return (role, value) if value else None


def _contains_tokens(container: list[str], candidate: list[str]) -> int | None:
    if not candidate or len(candidate) > len(container):
        return None
    for start in range(len(container) - len(candidate) + 1):
        if container[start : start + len(candidate)] == candidate:
            return start
    return None


def _remove_explicit_cross_role_duplicates(segments: list[dict]) -> int:
    removed = 0
    inferred = [segment for segment in segments if segment.get("_from_overlap_note")]
    for note_segment in inferred:
        note_tokens = normalized_words(str(note_segment.get("text", "")))
        if not note_tokens:
            continue
        for segment in segments:
            if (
                segment is note_segment
                or segment.get("role") == note_segment.get("role")
                or min(float(segment["end"]), float(note_segment["end"]))
                <= max(float(segment["start"]), float(note_segment["start"]))
            ):
                continue
            words = str(segment.get("text", "")).split()
            tokens = normalized_words(" ".join(words))
            position = _contains_tokens(tokens, note_tokens)
            if position is None or len(tokens) != len(words):
                continue
            del words[position : position + len(note_tokens)]
            segment["text"] = " ".join(words).strip(" ,.;:-")
            removed += len(note_tokens)
            break
    return removed


def _deduplicate_overlapping_role_segments(segments: list[dict]) -> tuple[list[dict], int]:
    active = [True] * len(segments)
    removed = 0
    for left_index, left in enumerate(segments):
        if not active[left_index]:
            continue
        left_tokens = normalized_words(str(left.get("text", "")))
        for right_index in range(left_index + 1, len(segments)):
            if not active[right_index]:
                continue
            right = segments[right_index]
            if (
                left.get("role") != right.get("role")
                or min(float(left["end"]), float(right["end"]))
                <= max(float(left["start"]), float(right["start"]))
            ):
                continue
            right_tokens = normalized_words(str(right.get("text", "")))
            if not left_tokens and not right_tokens:
                if left.get("unintelligible") and right.get("unintelligible"):
                    active[right_index] = False
                    left["start"] = min(float(left["start"]), float(right["start"]))
                    left["end"] = max(float(left["end"]), float(right["end"]))
                    removed += 1
                continue
            left_contains = _contains_tokens(left_tokens, right_tokens) is not None
            right_contains = _contains_tokens(right_tokens, left_tokens) is not None
            if not left_contains and not right_contains:
                continue
            if right_contains and len(right_tokens) > len(left_tokens):
                keep, discard, discard_index = right, left, left_index
            else:
                keep, discard, discard_index = left, right, right_index
            keep["start"] = min(float(keep["start"]), float(discard["start"]))
            keep["end"] = max(float(keep["end"]), float(discard["end"]))
            active[discard_index] = False
            removed += 1
            if discard_index == left_index:
                break
    return [segment for index, segment in enumerate(segments) if active[index]], removed


def _derive_overlap_flags(segments: list[dict]) -> None:
    for index, segment in enumerate(segments):
        start, end, role = (
            float(segment["start"]),
            float(segment["end"]),
            str(segment["role"]),
        )
        segment["overlap"] = any(
            other_index != index
            and str(other["role"]) != role
            and min(end, float(other["end"])) > max(start, float(other["start"]))
            for other_index, other in enumerate(segments)
        )


def normalize_owner_gold(
    gold: dict, *, allow_revealed_for_training: bool = False
) -> tuple[dict, dict]:
    """Convert owner-authored role labels and notes into scoreable gold segments."""
    normalized = copy.deepcopy(gold)
    rendered: list[dict] = []
    notes: list[dict] = []
    role_labeled_chunks = 0
    note_speech_chunks = 0
    ignored_source_segments = 0
    coarse_timing_sources = 0
    for source_index, source in enumerate(gold.get("segments", [])):
        if not isinstance(source, dict):
            rendered.append(source)
            continue
        clean_text, extracted, ignored = _extract_notes(str(source.get("text", "")))
        for note in extracted:
            notes.append({"source_segment_index": source_index, "text": note})
        if ignored:
            ignored_source_segments += 1
            continue
        chunks = _role_chunks(clean_text, str(source.get("role", "")))
        note_speeches = [
            speech
            for note in extracted
            if (speech := _note_speech(note)) is not None
        ]
        source_roles = {role for role, _text in chunks}
        source_roles.update(role for role, _text in note_speeches)
        coarse_timing = len(source_roles) > 1
        if coarse_timing:
            coarse_timing_sources += 1
        role_labeled_chunks += max(0, len(chunks) - int(bool(clean_text and not ROLE_LABEL_PATTERN.search(clean_text))))
        for role, text in chunks:
            segment = copy.deepcopy(source)
            segment.update(
                {
                    "role": role,
                    "text": text,
                    "source_segment_index": source_index,
                }
            )
            if coarse_timing:
                segment["timing_precision"] = "coarse_source_interval"
            rendered.append(segment)
        for role, text in note_speeches:
            segment = copy.deepcopy(source)
            segment.update(
                {
                    "role": role,
                    "text": text,
                    "unintelligible": False,
                    "source_segment_index": source_index,
                    "_from_overlap_note": True,
                    "timing_precision": "coarse_source_interval",
                }
            )
            rendered.append(segment)
            note_speech_chunks += 1
        if not chunks and not extracted and source.get("unintelligible"):
            segment = copy.deepcopy(source)
            segment["text"] = ""
            segment["source_segment_index"] = source_index
            rendered.append(segment)

    cross_role_words_removed = _remove_explicit_cross_role_duplicates(rendered)
    rendered = [
        segment
        for segment in rendered
        if segment.get("unintelligible") or normalized_words(str(segment.get("text", "")))
    ]
    rendered, duplicate_segments_removed = _deduplicate_overlapping_role_segments(rendered)
    for segment in rendered:
        segment.pop("_from_overlap_note", None)
    rendered.sort(key=lambda segment: (float(segment["start"]), int(segment.get("source_segment_index", 0))))
    _derive_overlap_flags(rendered)

    provenance = dict(normalized.get("annotation_provenance") or {})
    candidates_revealed = bool(provenance.get("model_candidates_revealed", False))
    if candidates_revealed and not allow_revealed_for_training:
        raise ValueError("Owner-reviewed gold cannot use revealed model candidates")
    provenance.update(
        {
            "workflow": "single_owner_text_and_role_v1",
            "owner_verified": True,
            "model_candidates_revealed": candidates_revealed,
        }
    )
    normalized["annotation_provenance"] = provenance
    normalized["segments"] = rendered
    audit = {
        "source_segment_count": len(gold.get("segments", [])),
        "normalized_segment_count": len(rendered),
        "note_count": len(notes),
        "notes": notes,
        "role_labeled_chunk_count": role_labeled_chunks,
        "note_speech_chunk_count": note_speech_chunks,
        "coarse_timing_source_count": coarse_timing_sources,
        "coarse_timing_segment_count": sum(
            segment.get("timing_precision") == "coarse_source_interval"
            for segment in rendered
        ),
        "ignored_source_segment_count": ignored_source_segments,
        "cross_role_duplicate_words_removed": cross_role_words_removed,
        "duplicate_segments_removed": duplicate_segments_removed,
        "revealed_candidate_training_only": bool(
            candidates_revealed and allow_revealed_for_training
        ),
    }
    normalized["owner_normalization_audit"] = audit
    validate_gold(normalized)
    return normalized, audit
