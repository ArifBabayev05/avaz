from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .quality import AZ_WORD_PATTERN, normalize_word, normalized_words


HYBRID_ROLE_ALIGNMENT_VERSION = "contextual-long-insert-boundary-v2"
LONG_INSERTED_GAP_SEC = 0.75
VERIFIED_LOCAL_ROLE_SOURCES = {"pbx_channel", "operator_voiceprint"}
_HYBRID_TOKEN_PATTERN = re.compile(
    rf"\d{{1,2}}:00|{AZ_WORD_PATTERN.pattern}", flags=re.UNICODE
)


_SYSTEM_PROMPT_PHRASES = (
    ("lütfən", "xətdə", "gözləyin"),
    ("lütfən", "xəttə", "gözləyin"),
    ("siz", "danışığınızı", "bir", "az", "sonra", "davam", "edə", "bilərsiniz"),
    ("пожалуйста", "подождите"),
    ("вы", "сможете", "продолжить", "свой", "разговор"),
    ("вы", "сможете", "продолжить", "свой", "razgovor"),
)


def _text_tokens(text: str) -> list[dict]:
    tokens: list[dict] = []
    previous_end = 0
    for match in _HYBRID_TOKEN_PATTERN.finditer(text):
        separator = text[previous_end : match.start()]
        rendered = match.group(0)
        normalized = normalize_word(rendered)
        if re.fullmatch(r"\d{1,2}:00", normalized):
            normalized = normalized.split(":", 1)[0]
        tokens.append(
            {
                "text": rendered,
                "normalized": normalized,
                "sentence_break_before": bool(re.search(r"[.!?]", separator)),
            }
        )
        previous_end = match.end()
    return tokens


_ONES = {
    1: "bir",
    2: "iki",
    3: "üç",
    4: "dörd",
    5: "beş",
    6: "altı",
    7: "yeddi",
    8: "səkkiz",
    9: "doqquz",
}
_TENS = {
    10: "on",
    20: "iyirmi",
    30: "otuz",
    40: "qırx",
    50: "əlli",
    60: "altmış",
    70: "yetmiş",
    80: "səksən",
    90: "doxsan",
}


def _integer_words(value: int) -> list[str]:
    if value == 0:
        return ["nol"]
    words: list[str] = []
    if value >= 1000:
        thousands = value // 1000
        if thousands > 1:
            words.extend(_integer_words(thousands))
        words.append("min")
        value %= 1000
    if value >= 100:
        hundreds = value // 100
        if hundreds > 1:
            words.append(_ONES[hundreds])
        words.append("yüz")
        value %= 100
    if value >= 10:
        words.append(_TENS[(value // 10) * 10])
        value %= 10
    if value:
        words.append(_ONES[value])
    return words


def _number_words(value: str) -> list[str]:
    if not value.isdigit():
        return [value]
    leading_zero_count = len(value) - len(value.lstrip("0"))
    remaining = value[leading_zero_count:]
    words = ["nol"] * leading_zero_count
    if remaining:
        words.extend(_integer_words(int(remaining)))
    return words or ["nol"]


def _alignment_units(tokens: list[dict]) -> list[dict]:
    units: list[dict] = []
    for target_index, token in enumerate(tokens):
        for normalized in _number_words(token["normalized"]):
            units.append(
                {"normalized": normalized, "target_index": target_index}
            )
    return units


def _role_tokens(result: dict) -> list[dict]:
    tokens: list[dict] = []
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            for normalized in normalized_words(str(word.get("text", ""))):
                tokens.append({**word, "normalized": normalized})
    return tokens


def _provider_probability(words: list[dict]) -> float | None:
    values = [
        float(word["probability"])
        for word in words
        if isinstance(word.get("probability"), (int, float))
        and not isinstance(word.get("probability"), bool)
        and math.isfinite(float(word["probability"]))
        and 0.0 <= float(word["probability"]) <= 1.0
    ]
    return round(min(values), 4) if values else None


def _intervals(start: float, end: float, count: int) -> list[tuple[float, float]]:
    if count <= 0:
        return []
    if end <= start:
        end = start + 0.02 * count
    width = (end - start) / count
    return [
        (round(start + width * index, 3), round(start + width * (index + 1), 3))
        for index in range(count)
    ]


def _speaker_for_insert(
    *, role_tokens: list[dict], provider_index: int, target_index: int, count: int
) -> tuple[dict, bool]:
    previous = role_tokens[provider_index - 1] if provider_index > 0 else None
    following = (
        role_tokens[provider_index] if provider_index < len(role_tokens) else None
    )
    if previous is None and following is None:
        return {"speaker": "unknown", "role": "unknown"}, True
    if previous is None:
        return following, False
    if following is None:
        return previous, False
    boundary_uncertain = previous.get("role") != following.get("role")
    if boundary_uncertain:
        return {"speaker": "unknown", "role": "unknown"}, True
    if target_index < count / 2:
        return previous, boundary_uncertain
    return following, boundary_uncertain


def _mark_system_prompt_words(words: list[dict]) -> int:
    normalized = [
        str(word.get("normalized") or normalize_word(str(word.get("text", "")))).lower()
        for word in words
    ]
    marked: set[int] = set()
    for phrase in _SYSTEM_PROMPT_PHRASES:
        width = len(phrase)
        for start in range(len(normalized) - width + 1):
            if tuple(normalized[start : start + width]) != phrase:
                continue
            marked.update(range(start, start + width))
    for index in marked:
        words[index]["speaker"] = "system"
        words[index]["role"] = "system"
        words[index]["role_source"] = "system_prompt_lexicon"
        words[index]["role_boundary_uncertain"] = False
        words[index]["role_boundary_reason"] = None
    return len(marked)


def _normalize_sequential_word_timings(words: list[dict]) -> int:
    normalized = 0
    for previous, current in zip(words, words[1:]):
        if (
            previous.get("role") != current.get("role")
            or previous.get("speaker") != current.get("speaker")
            or previous.get("overlap")
            or current.get("overlap")
        ):
            continue
        previous_start = float(previous.get("start", 0.0))
        previous_end = float(previous.get("end", previous_start))
        current_start = float(current.get("start", previous_end))
        current_end = float(current.get("end", current_start))
        if current_start >= previous_end:
            continue
        if current_start < previous_start:
            current["start"] = previous_end
            current["end"] = max(current_end, previous_end)
            previous["timing_overlap_normalized"] = True
            current["timing_overlap_normalized"] = True
            normalized += 1
            continue
        boundary = round((previous_end + current_start) / 2.0, 3)
        boundary = max(previous_start, min(current_end, boundary))
        previous["end"] = boundary
        current["start"] = boundary
        previous["timing_overlap_normalized"] = True
        current["timing_overlap_normalized"] = True
        normalized += 1
    return normalized


def _audio_duration(result: dict) -> float | None:
    for raw in (
        result.get("audio", {}).get("duration_sec"),
        result.get("transcript", {}).get("audio_duration_sec"),
    ):
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)) and raw > 0:
            return float(raw)
    return None


def _clamp_word_timings(words: list[dict], duration_sec: float | None) -> int:
    if duration_sec is None:
        return 0
    clamped = 0
    for word in words:
        original_start = float(word.get("start", 0.0))
        original_end = float(word.get("end", original_start))
        start = max(0.0, min(duration_sec, original_start))
        end = max(start, min(duration_sec, original_end))
        if start != original_start or end != original_end:
            word["start"] = round(start, 3)
            word["end"] = round(end, 3)
            word["timing_clamped_to_audio"] = True
            clamped += 1
    return clamped


def _segments_from_words(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    for word in words:
        if (
            not segments
            or segments[-1]["role"] != word["role"]
            or segments[-1].get("overlap", False) != word.get("overlap", False)
            or word["start"] - segments[-1]["end"] > 1.0
            or word.get("sentence_break_before") is True
        ):
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "text": word["text"],
                    "speaker": word.get("speaker", "unknown"),
                    "role": word.get("role", "unknown"),
                    "overlap": bool(word.get("overlap", False)),
                    "words": [word],
                }
            )
        else:
            segment = segments[-1]
            segment["end"] = max(segment["end"], word["end"])
            segment["text"] = f"{segment['text']} {word['text']}"
            segment["words"].append(word)
    return segments


def normalize_result_word_timings(result: dict) -> int:
    normalized = 0
    for segment in result.get("transcript", {}).get("segments", []):
        words = segment.get("words", [])
        normalized += _normalize_sequential_word_timings(words)
        if words:
            segment["start"] = min(float(word["start"]) for word in words)
            segment["end"] = max(float(word["end"]) for word in words)
    if normalized:
        alignment = result.get("ensemble", {}).get("alignment")
        if not isinstance(alignment, dict):
            alignment = result.setdefault("alignment", {})
        alignment["timing_overlap_normalized_count"] = int(
            alignment.get("timing_overlap_normalized_count", 0)
        ) + normalized
    return normalized


def merge_local_diarization(result: dict, local_result: dict) -> dict:
    """Keep overlap-capable local turns and infer their roles from hybrid words."""
    turns = local_result.get("diarization", {}).get("turns", [])
    if not turns:
        return result
    merged = copy.deepcopy(result)
    words = [
        word
        for segment in merged.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    scores: dict[str, Counter] = {}
    for turn in turns:
        speaker = str(turn.get("speaker", "unknown"))
        turn_start = float(turn.get("start", 0.0))
        turn_end = float(turn.get("end", turn_start))
        counter = scores.setdefault(speaker, Counter())
        for word in words:
            role = str(word.get("role", "unknown"))
            if role not in {"operator", "customer"}:
                continue
            word_start = float(word.get("start", 0.0))
            word_end = float(word.get("end", word_start))
            overlap = max(0.0, min(turn_end, word_end) - max(turn_start, word_start))
            if overlap:
                counter[role] += overlap

    speakers = sorted(scores)
    inferred: dict[str, str] = {}
    if len(speakers) == 2:
        left, right = speakers
        direct = scores[left]["operator"] + scores[right]["customer"]
        swapped = scores[left]["customer"] + scores[right]["operator"]
        if direct or swapped:
            inferred = (
                {left: "operator", right: "customer"}
                if direct >= swapped
                else {left: "customer", right: "operator"}
            )
    if not inferred:
        for speaker, role_scores in scores.items():
            if role_scores:
                inferred[speaker] = role_scores.most_common(1)[0][0]

    overlap_intervals = [
        (float(start), float(end))
        for start, end in local_result.get("diarization", {}).get(
            "overlap_intervals", []
        )
        if float(end) > float(start)
    ]
    marked = 0
    for word in words:
        start = float(word.get("start", 0.0))
        end = float(word.get("end", start))
        is_overlap = any(
            min(end, interval_end) - max(start, interval_start) >= 0.02
            for interval_start, interval_end in overlap_intervals
        )
        if is_overlap and not word.get("overlap"):
            word["overlap"] = True
            word["overlap_source"] = "local_diarization"
            marked += 1
    for segment in merged.get("transcript", {}).get("segments", []):
        segment["overlap"] = any(
            bool(word.get("overlap")) for word in segment.get("words", [])
        )

    merged["diarization"] = copy.deepcopy(local_result["diarization"])
    merged["role_mapping"] = {
        **merged.get("role_mapping", {}),
        **inferred,
    }
    merged["local_diarization_transfer"] = {
        "strategy": "temporal_role_vote_v1",
        "speaker_mapping": inferred,
        "overlap_word_count": marked,
        "overlap_interval_count": len(overlap_intervals),
    }
    return merged


def _selected_local_role_source(local_result: dict) -> str:
    selected = str(local_result.get("selected_pass", ""))
    attempts = list(local_result.get("attempts", []))
    selected_attempt = next(
        (
            attempt
            for attempt in attempts
            if str(attempt.get("name", "")) == selected
        ),
        attempts[-1] if attempts else {},
    )
    return str(selected_attempt.get("role_source") or "unverified")


def _timed_words(result: dict) -> list[dict]:
    return [
        word
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if word.get("start") is not None and word.get("end") is not None
    ]


def merge_verified_local_roles(result: dict, local_result: dict) -> dict:
    """Transfer authoritative PBX/voiceprint roles onto the cloud transcript.

    Text still comes from the measured cloud ensemble. Roles come from the local
    channel or enrolled-voice identity whenever timing provides unambiguous
    evidence. Ambiguous overlap is left unknown instead of silently guessing.
    """

    role_source = _selected_local_role_source(local_result)
    if role_source not in VERIFIED_LOCAL_ROLE_SOURCES:
        return result

    merged = copy.deepcopy(result)
    cloud_words = _timed_words(merged)
    local_words = [
        word
        for word in _timed_words(local_result)
        if str(word.get("role", "")).lower() in {"operator", "customer"}
    ]
    role_mapping = {
        str(speaker): str(role).lower()
        for speaker, role in local_result.get("role_mapping", {}).items()
        if str(role).lower() in {"operator", "customer"}
    }
    turns = [
        {
            "start": float(turn.get("start", 0.0)),
            "end": float(turn.get("end", turn.get("start", 0.0))),
            "role": role_mapping.get(str(turn.get("speaker", ""))),
        }
        for turn in local_result.get("diarization", {}).get("turns", [])
        if role_mapping.get(str(turn.get("speaker", "")))
    ]

    assigned = 0
    exact_assigned = 0
    temporal_assigned = 0
    unresolved = 0
    preserved_system = 0
    for word in cloud_words:
        if str(word.get("role", "")).lower() == "system":
            preserved_system += 1
            continue
        start = float(word["start"])
        end = float(word["end"])
        token = normalize_word(str(word.get("text", "")))
        exact_roles: Counter[str] = Counter()
        for local_word in local_words:
            if normalize_word(str(local_word.get("text", ""))) != token:
                continue
            local_start = float(local_word["start"])
            local_end = float(local_word["end"])
            overlap = max(0.0, min(end, local_end) - max(start, local_start))
            if overlap > 0.0:
                exact_roles[str(local_word["role"]).lower()] += overlap

        selected_role: str | None = None
        transfer_source: str | None = None
        if exact_roles:
            ranked = exact_roles.most_common()
            if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
                selected_role = ranked[0][0]
                transfer_source = "verified_local_exact_word_timing"

        if selected_role is None:
            temporal_roles: Counter[str] = Counter()
            for turn in turns:
                overlap = max(
                    0.0,
                    min(end, float(turn["end"]))
                    - max(start, float(turn["start"])),
                )
                if overlap > 0.0:
                    temporal_roles[str(turn["role"])] += overlap
            ranked = temporal_roles.most_common()
            if ranked and (
                len(ranked) == 1
                or ranked[0][1] >= 0.75 * max(end - start, 1e-9)
                and ranked[0][1] > ranked[1][1]
            ):
                selected_role = ranked[0][0]
                transfer_source = "verified_local_diarization_timing"

        original_role = str(word.get("role") or "unknown")
        word["cloud_role_before_verified_transfer"] = original_role
        if selected_role is None:
            word["role"] = "unknown"
            word["role_source"] = "verified_local_timing_ambiguous"
            word["role_boundary_uncertain"] = True
            word["role_boundary_reason"] = "verified_local_timing_ambiguous"
            unresolved += 1
            continue
        word["role"] = selected_role
        word["role_source"] = transfer_source
        word["role_boundary_uncertain"] = False
        word["role_boundary_reason"] = None
        assigned += 1
        exact_assigned += transfer_source == "verified_local_exact_word_timing"
        temporal_assigned += transfer_source == "verified_local_diarization_timing"

    if cloud_words:
        merged.setdefault("transcript", {})["segments"] = _segments_from_words(
            cloud_words
        )
    scored_word_count = assigned + unresolved
    coverage = round(assigned / max(scored_word_count, 1), 4)
    merged["role_mapping"] = role_mapping
    merged["role_identity"] = {
        "source": role_source,
        "verified": True,
        "requires_human_review": unresolved > 0,
        "verified_role_word_coverage": coverage,
    }
    merged["verified_local_role_transfer"] = {
        "strategy": "authoritative_local_role_timing_v1",
        "source": role_source,
        "assigned_word_count": assigned,
        "exact_word_timing_count": exact_assigned,
        "diarization_timing_count": temporal_assigned,
        "unresolved_word_count": unresolved,
        "preserved_system_word_count": preserved_system,
        "word_coverage": coverage,
    }
    return merged


def exclude_system_segments(result: dict) -> dict:
    """Keep IVR speech in audit metadata while excluding it from the business transcript."""
    filtered = copy.deepcopy(result)
    transcript = filtered.setdefault("transcript", {})
    kept: list[dict] = []
    ignored: list[dict] = []
    for segment in transcript.get("segments", []):
        words = list(segment.get("words", []))
        is_system = (
            bool(words)
            and all(str(word.get("role", "unknown")) == "system" for word in words)
            and any(
                word.get("role_source") == "system_prompt_lexicon"
                for word in words
            )
        )
        (ignored if is_system else kept).append(segment)
    transcript["segments"] = kept
    transcript["text"] = " ".join(
        (
            str(segment.get("text", "")).strip()
            or " ".join(
                str(word.get("text", "")).strip()
                for word in segment.get("words", [])
                if str(word.get("text", "")).strip()
            )
        )
        for segment in kept
        if str(segment.get("text", "")).strip() or segment.get("words")
    )
    transcript["ignored_system_segments"] = ignored
    ignored_words = sum(
        len(segment.get("words", []))
        or len(_text_tokens(str(segment.get("text", ""))))
        for segment in ignored
    )
    summary = filtered.setdefault("summary", {})
    summary["ignored_system_segment_count"] = len(ignored)
    summary["ignored_system_word_count"] = ignored_words
    summary["word_count"] = sum(
        len(segment.get("words", []))
        or len(_text_tokens(str(segment.get("text", ""))))
        for segment in kept
    )
    summary["role_word_counts"] = {
        role: sum(
            word.get("role") == role
            for segment in kept
            for word in segment.get("words", [])
        )
        for role in ("operator", "customer", "system", "unknown")
    }
    return filtered


def _global_alignment(
    target_tokens: list[dict], provider_tokens: list[dict]
) -> tuple[list[int | None], int]:
    left = [token["normalized"] for token in target_tokens]
    right = [token["normalized"] for token in provider_tokens]
    rows = len(left) + 1
    columns = len(right) + 1
    costs = [[0.0] * columns for _ in range(rows)]
    moves = [[""] * columns for _ in range(rows)]
    for index in range(1, rows):
        costs[index][0] = costs[index - 1][0] + 0.9
        moves[index][0] = "insert"
    for index in range(1, columns):
        costs[0][index] = costs[0][index - 1] + 0.8
        moves[0][index] = "delete"
    for left_index in range(1, rows):
        for right_index in range(1, columns):
            exact = left[left_index - 1] == right[right_index - 1]
            similarity = SequenceMatcher(
                None, left[left_index - 1], right[right_index - 1]
            ).ratio()
            substitution_cost = 0.0 if exact else 0.65 + 0.5 * (1.0 - similarity)
            options = (
                (costs[left_index - 1][right_index - 1] + substitution_cost, "pair"),
                (costs[left_index - 1][right_index] + 0.9, "insert"),
                (costs[left_index][right_index - 1] + 0.8, "delete"),
            )
            costs[left_index][right_index], moves[left_index][right_index] = min(
                options, key=lambda item: item[0]
            )

    mapping: list[int | None] = [None] * len(left)
    exact_count = 0
    left_index = len(left)
    right_index = len(right)
    while left_index or right_index:
        move = moves[left_index][right_index]
        if move == "pair":
            mapping[left_index - 1] = right_index - 1
            exact_count += int(left[left_index - 1] == right[right_index - 1])
            left_index -= 1
            right_index -= 1
        elif move == "insert":
            left_index -= 1
        elif move == "delete":
            right_index -= 1
        else:
            raise ValueError("Token alignment could not be reconstructed")
    return mapping, exact_count


def fuse_results(
    *,
    text_result: dict,
    role_result: dict,
    allow_unmapped_timing: bool = False,
) -> dict:
    if text_result.get("source_id") != role_result.get("source_id"):
        raise ValueError("Text and role results refer to different audio")
    role_identity = role_result.get("role_identity", {})
    provider_roles_returned = bool(
        role_result.get("capabilities", {}).get("native_roles_returned") is True
        or role_identity.get("provider_native_labels_returned") is True
        or (
            role_identity.get("source") == "provider_native_role"
            and role_identity.get("verified") is True
        )
        or (
            role_identity.get("source")
            == "audio_context_roles_aligned_to_provider_timestamps"
            and role_identity.get("provider_timestamps_returned") is True
        )
    )
    provider_timestamps_returned = bool(
        role_result.get("capabilities", {}).get("word_timestamps_returned") is True
    )
    if not provider_roles_returned and not (
        allow_unmapped_timing and provider_timestamps_returned
    ):
        raise ValueError("Role result has no provider-native role labels")

    text = str(text_result.get("transcript", {}).get("text", "")).strip()
    if not text:
        text = " ".join(
            str(segment.get("text", ""))
            for segment in text_result.get("transcript", {}).get("segments", [])
        ).strip()
    target = _text_tokens(text)
    target_units = _alignment_units(target)
    provider = _role_tokens(role_result)
    if not target or not provider:
        raise ValueError("Both results must contain transcript words")

    matcher = SequenceMatcher(
        None,
        [token["normalized"] for token in target_units],
        [token["normalized"] for token in provider],
        autojunk=False,
    )
    unit_mapping, unit_exact_count = _global_alignment(target_units, provider)
    mappings: list[list[int]] = [[] for _ in target]
    exact_units: list[list[bool]] = [[] for _ in target]
    for unit_index, unit in enumerate(target_units):
        provider_index = unit_mapping[unit_index]
        if provider_index is not None:
            mappings[unit["target_index"]].append(provider_index)
        exact_units[unit["target_index"]].append(
            provider_index is not None
            and unit["normalized"] == provider[provider_index]["normalized"]
        )
    exact_count = sum(bool(flags) and all(flags) for flags in exact_units)
    emitted: list[dict] = []
    uncertain_count = 0
    target_index = 0
    while target_index < len(target):
        provider_indices = mappings[target_index]
        if provider_indices:
            first_provider_index = min(provider_indices)
            last_provider_index = max(provider_indices)
            provider_span = provider[
                first_provider_index : last_provider_index + 1
            ]
            role_counts = Counter(word.get("role", "unknown") for word in provider_span)
            role = role_counts.most_common(1)[0][0]
            provider_word = next(
                (word for word in provider_span if word.get("role") == role),
                provider_span[0],
            )
            end = float(provider_span[-1]["end"])
            if target_index + 1 < len(target):
                next_provider_indices = mappings[target_index + 1]
                if next_provider_indices and min(next_provider_indices) > last_provider_index + 1:
                    end = float(provider[min(next_provider_indices) - 1]["end"])
            mixed_roles = len(role_counts) > 1
            exact_alignment = bool(exact_units[target_index]) and all(
                exact_units[target_index]
            )
            timing_probability = _provider_probability(provider_span)
            if mixed_roles:
                role = "unknown"
                provider_word = {"speaker": "unknown", "role": "unknown"}
            uncertain_count += int(mixed_roles)
            emitted.append(
                {
                    **target[target_index],
                    "text_token_index": target_index,
                    "start": round(float(provider_span[0]["start"]), 3),
                    "end": round(end, 3),
                    "speaker": provider_word.get("speaker", "unknown"),
                    "role": role,
                    "probability": (
                        timing_probability if exact_alignment else None
                    ),
                    "probability_source": (
                        "timing_provider_exact_token"
                        if exact_alignment and timing_probability is not None
                        else None
                    ),
                    "timing_probability": timing_probability,
                    "overlap": bool(provider_word.get("overlap", False)),
                    "alignment": (
                        "exact_token" if exact_alignment else "substituted_token"
                    ),
                    "role_boundary_uncertain": mixed_roles,
                    "role_boundary_reason": (
                        "mixed_provider_roles" if mixed_roles else None
                    ),
                }
            )
            target_index += 1
            continue

        inserted_start = target_index
        while target_index < len(target) and not mappings[target_index]:
            target_index += 1
        inserted = target[inserted_start:target_index]
        previous_index = next(
            (
                max(mappings[index])
                for index in range(inserted_start - 1, -1, -1)
                if mappings[index]
            ),
            None,
        )
        following_index = next(
            (
                min(mappings[index])
                for index in range(target_index, len(target))
                if mappings[index]
            ),
            None,
        )
        previous = provider[previous_index] if previous_index is not None else None
        following = provider[following_index] if following_index is not None else None
        start = (
            float(previous["end"])
            if previous
            else max(0.0, float(following["start"]) - 0.08 * len(inserted))
        )
        end = float(following["start"]) if following else start + 0.08 * len(inserted)
        timings = _intervals(start, end, len(inserted))
        provider_anchor = following_index if previous_index is None else previous_index + 1
        for index, (target_word, timing) in enumerate(zip(inserted, timings)):
            speaker_word, boundary_uncertain = _speaker_for_insert(
                role_tokens=provider,
                provider_index=provider_anchor,
                target_index=index,
                count=len(inserted),
            )
            long_gap_boundary = (
                len(inserted) == 1
                and timing[1] - timing[0] >= LONG_INSERTED_GAP_SEC
            )
            if long_gap_boundary:
                speaker_word = {"speaker": "unknown", "role": "unknown"}
                boundary_uncertain = True
            uncertain_count += int(boundary_uncertain)
            emitted.append(
                {
                    **target_word,
                    "text_token_index": inserted_start + index,
                    "start": timing[0],
                    "end": timing[1],
                    "speaker": speaker_word.get("speaker", "unknown"),
                    "role": speaker_word.get("role", "unknown"),
                    "probability": None,
                    "probability_source": None,
                    "timing_probability": None,
                    "overlap": False,
                    "alignment": "inserted_between_anchors",
                    "role_boundary_uncertain": boundary_uncertain,
                    "role_boundary_reason": (
                        "long_inserted_gap"
                        if long_gap_boundary
                        else "provider_role_transition"
                        if boundary_uncertain
                        else None
                    ),
                }
            )

    system_prompt_word_count = _mark_system_prompt_words(emitted)
    timing_overlap_normalized_count = _normalize_sequential_word_timings(emitted)
    timing_clamped_count = _clamp_word_timings(
        emitted, _audio_duration(role_result)
    )
    segments = _segments_from_words(emitted)

    exact_ratio = exact_count / max(len(target), 1)
    return {
        "schema_version": 1,
        "benchmark_type": "hybrid_text_and_provider_roles",
        "source_id": text_result["source_id"],
        "provider": "hybrid",
        "model": f"{text_result.get('model')}+{role_result.get('model')}",
        "audio": role_result.get("audio"),
        "transcript": {
            "name": "hybrid-openrouter-text-elevenlabs-roles",
            "model": text_result.get("model"),
            "language": "aze",
            "text": text,
            "segments": segments,
        },
        "role_mapping": role_result.get("role_mapping", {}),
        "role_identity": {
            "source": "provider_native_role_transferred_by_token_alignment",
            "verified": False,
            "provider_role_source_verified": True,
            "system_prompt_lexicon_applied": system_prompt_word_count > 0,
            "system_prompt_word_count": system_prompt_word_count,
            "requires_human_review": True,
        },
        "alignment": {
            "text_token_count": len(target),
            "alignment_unit_count": len(target_units),
            "role_token_count": len(provider),
            "exact_token_count": exact_count,
            "exact_token_ratio": round(exact_ratio, 4),
            "exact_alignment_unit_count": unit_exact_count,
            "sequence_match_ratio": round(matcher.ratio(), 4),
            "timing_overlap_normalized_count": timing_overlap_normalized_count,
            "timing_clamped_to_audio_count": timing_clamped_count,
            "role_boundary_uncertain_word_count": uncertain_count,
            "status": "review_required",
        },
        "summary": {
            "status": "review_required",
            "word_count": len(emitted),
            "role_word_counts": {
                role: sum(word.get("role") == role for word in emitted)
                for role in ("operator", "customer", "system", "unknown")
            },
            "accuracy_status": "awaiting_human_reference",
        },
    }


def fuse_role_aware_results(*, role_aware_result: dict, timing_result: dict) -> dict:
    """Align audio-context roles and overlap labels to provider word timestamps."""
    annotations: list[dict] = []
    text_parts: list[str] = []
    for segment in role_aware_result.get("transcript", {}).get("segments", []):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        text_parts.append(text)
        role = str(segment.get("role", "unknown"))
        if role not in {"operator", "customer", "system", "unknown"}:
            role = "unknown"
        annotations.extend(
            {
                "role": role,
                "overlap": bool(segment.get("overlap", False)),
            }
            for _token in _text_tokens(text)
        )
    if not annotations:
        raise ValueError("Role-aware result contains no transcript words")

    text_result = copy.deepcopy(role_aware_result)
    text_result.setdefault("transcript", {})["text"] = " ".join(text_parts)
    aligned = fuse_results(
        text_result=text_result,
        role_result=timing_result,
        allow_unmapped_timing=True,
    )
    words = [
        word
        for segment in aligned.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    for word in words:
        index = word.get("text_token_index")
        if not isinstance(index, int) or not 0 <= index < len(annotations):
            continue
        annotation = annotations[index]
        role = annotation["role"]
        word["role"] = role
        word["speaker"] = (
            "agent" if role == "operator" else role if role != "unknown" else "unknown"
        )
        word["overlap"] = annotation["overlap"]
        word["role_source"] = "audio_context_model"
        word["role_boundary_uncertain"] = role == "unknown"
        word["role_boundary_reason"] = (
            "audio_context_role_unknown" if role == "unknown" else None
        )
    aligned["transcript"]["segments"] = _segments_from_words(words)
    aligned["transcript"]["text"] = " ".join(text_parts)
    aligned["model"] = (
        f"{role_aware_result.get('model')}+{timing_result.get('model')}"
    )
    aligned["derived_from_model"] = role_aware_result.get("model")
    aligned["role_mapping"] = {
        "agent": "operator",
        "customer": "customer",
        "system": "system",
    }
    aligned["role_identity"] = {
        "source": "audio_context_roles_aligned_to_provider_timestamps",
        "verified": False,
        "provider_timestamps_returned": True,
        "requires_human_review": True,
    }
    aligned["summary"]["role_word_counts"] = {
        role: sum(word.get("role") == role for word in words)
        for role in ("operator", "customer", "system", "unknown")
    }
    return aligned


def map_provider_speaker_roles(
    *,
    role_aware_result: dict,
    provider_result: dict,
    use_word_level_roles: bool = False,
) -> dict:
    """Map provider speaker IDs to business roles without replacing provider text."""
    if role_aware_result.get("source_id") != provider_result.get("source_id"):
        raise ValueError("Role-aware and provider results refer to different audio")

    annotations: list[dict] = []
    for segment in role_aware_result.get("transcript", {}).get("segments", []):
        role = str(segment.get("role", "unknown"))
        if role not in {"operator", "customer", "system", "unknown"}:
            role = "unknown"
        for token in _text_tokens(str(segment.get("text", ""))):
            annotations.append(
                {
                    **token,
                    "role": role,
                    "overlap": bool(segment.get("overlap", False)),
                }
            )
    if not annotations:
        raise ValueError("Role-aware result contains no transcript words")

    words = [
        word
        for segment in provider_result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    provider_units: list[dict] = []
    for word_index, word in enumerate(words):
        for normalized in normalized_words(str(word.get("text", ""))):
            provider_units.append(
                {"normalized": normalized, "word_index": word_index}
            )
    if not provider_units:
        raise ValueError("Provider result contains no timestamped words")

    annotation_units: list[dict] = []
    for annotation_index, annotation in enumerate(annotations):
        for normalized in _number_words(annotation["normalized"]):
            annotation_units.append(
                {"normalized": normalized, "annotation_index": annotation_index}
            )
    unit_mapping, exact_count = _global_alignment(annotation_units, provider_units)
    role_scores: dict[str, Counter] = {}
    word_role_scores: dict[int, Counter] = {}
    overlap_votes: dict[int, Counter] = {}
    accepted_pairs = 0
    for annotation_unit, provider_index in zip(annotation_units, unit_mapping):
        if provider_index is None:
            continue
        provider_unit = provider_units[provider_index]
        similarity = SequenceMatcher(
            None, annotation_unit["normalized"], provider_unit["normalized"]
        ).ratio()
        if similarity < 0.55:
            continue
        annotation = annotations[annotation_unit["annotation_index"]]
        role = annotation["role"]
        word_index = int(provider_unit["word_index"])
        speaker = str(words[word_index].get("speaker", "unknown"))
        if speaker == "unknown":
            continue
        if role in {"operator", "customer"}:
            role_scores.setdefault(speaker, Counter())[role] += similarity
        if role in {"operator", "customer", "system"}:
            word_role_scores.setdefault(word_index, Counter())[role] += similarity
        overlap_votes.setdefault(word_index, Counter())[bool(annotation["overlap"])] += similarity
        accepted_pairs += 1

    speakers = sorted(
        {
            str(word.get("speaker", "unknown"))
            for word in words
            if str(word.get("speaker", "unknown")) != "unknown"
        }
    )
    mapping: dict[str, str] = {}
    if len(speakers) == 2:
        first, second = speakers
        direct = role_scores.get(first, Counter())["operator"] + role_scores.get(
            second, Counter()
        )["customer"]
        swapped = role_scores.get(first, Counter())["customer"] + role_scores.get(
            second, Counter()
        )["operator"]
        if max(direct, swapped) > 0:
            mapping = (
                {first: "operator", second: "customer"}
                if direct >= swapped
                else {first: "customer", second: "operator"}
            )
    else:
        for speaker in speakers:
            scores = role_scores.get(speaker, Counter())
            if scores:
                mapping[speaker] = scores.most_common(1)[0][0]

    mapped = copy.deepcopy(provider_result)
    mapped_words = [
        word
        for segment in mapped.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    for word_index, word in enumerate(mapped_words):
        speaker = str(word.get("speaker", "unknown"))
        local_scores = word_role_scores.get(word_index, Counter())
        existing_role = str(word.get("role", "unknown"))
        existing_role_source = str(word.get("role_source", ""))
        local_role = local_scores.most_common(1)[0][0] if local_scores else None
        lexicon_system = (
            existing_role == "system"
            and existing_role_source == "system_prompt_lexicon"
        )
        word["role"] = (
            "system"
            if lexicon_system
            else local_role
            if use_word_level_roles and local_role in {"operator", "customer"}
            else mapping.get(speaker, "unknown")
        )
        votes = overlap_votes.get(word_index, Counter())
        if votes:
            word["overlap"] = votes[True] > votes[False]
            word["overlap_source"] = "role_aware_token_alignment"
        word["role_source"] = (
            "system_prompt_lexicon"
            if lexicon_system
            else "word_level_role_aware_alignment"
            if use_word_level_roles and local_role in {"operator", "customer"}
            else "speaker_level_role_aware_alignment"
        )
    system_prompt_word_count = _mark_system_prompt_words(mapped_words)
    mapped["transcript"]["segments"] = _segments_from_words(mapped_words)
    mapped["role_mapping"] = mapping
    mapped["role_identity"] = {
        "source": "provider_speaker_ids_mapped_by_role_aware_token_alignment",
        "verified": False,
        "system_prompt_lexicon_applied": system_prompt_word_count > 0,
        "system_prompt_word_count": system_prompt_word_count,
        "requires_human_review": True,
    }
    mapped["diarization"] = {
        "turns": [
            {
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", segment.get("start", 0.0))),
                "speaker": str(segment.get("speaker", "unknown")),
            }
            for segment in provider_result.get("transcript", {}).get("segments", [])
            if str(segment.get("speaker", "unknown")) != "unknown"
        ],
        "overlap_intervals": [],
    }
    mapped["model"] = (
        f"{provider_result.get('model')}+roles:{role_aware_result.get('model')}"
    )
    mapped["speaker_role_transfer"] = {
        "strategy": "global_token_alignment_v1",
        "word_level_roles": use_word_level_roles,
        "speaker_mapping": mapping,
        "accepted_alignment_pairs": accepted_pairs,
        "exact_alignment_pairs": exact_count,
        "speaker_role_scores": {
            speaker: {role: round(float(score), 4) for role, score in scores.items()}
            for speaker, scores in role_scores.items()
        },
    }
    mapped.setdefault("summary", {})["role_word_counts"] = {
        role: sum(word.get("role") == role for word in mapped_words)
        for role in ("operator", "customer", "system", "unknown")
    }
    return mapped


def _chunk_text_rows(result: dict) -> list[dict]:
    rows = [
        {
            "index": int(segment.get("chunk_index", index)),
            "start_sec": float(segment["start"]),
            "end_sec": float(segment["end"]),
            "text": str(segment.get("text", "")).strip(),
        }
        for index, segment in enumerate(
            result.get("transcript", {}).get("segments", [])
        )
        if segment.get("timing_source") == "audio_chunk_boundary"
        and str(segment.get("text", "")).strip()
    ]
    if rows:
        return sorted(rows, key=lambda item: (item["start_sec"], item["index"]))

    diagnostics = result.get("chunking", {}).get("chunks", [])
    merged_tokens = _text_tokens(str(result.get("transcript", {}).get("text", "")))
    cursor = 0
    reconstructed: list[dict] = []
    for diagnostic in sorted(
        diagnostics, key=lambda item: (item.get("position", 0), item.get("index", 0))
    ):
        if diagnostic.get("status") != "merged":
            continue
        input_count = int(diagnostic.get("input_word_count", 0))
        dropped = int(diagnostic.get("dropped_prefix_word_count", 0))
        kept = max(0, input_count - dropped)
        prefix = merged_tokens[max(0, cursor - dropped) : cursor]
        suffix = merged_tokens[cursor : cursor + kept]
        cursor += kept
        tokens = [*prefix, *suffix]
        if not tokens:
            continue
        reconstructed.append(
            {
                "index": int(diagnostic.get("index", len(reconstructed))),
                "start_sec": float(diagnostic["start_sec"]),
                "end_sec": float(diagnostic["end_sec"]),
                "text": " ".join(token["text"] for token in tokens),
            }
        )
    return reconstructed


def _slice_timing_result(result: dict, *, start: float, end: float) -> dict:
    sliced = copy.deepcopy(result)
    words = [
        copy.deepcopy(word)
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if float(word.get("end", word.get("start", 0.0))) > start
        and float(word.get("start", 0.0)) < end
    ]
    sliced.setdefault("transcript", {})["segments"] = _segments_from_words(words)
    sliced["transcript"]["text"] = " ".join(
        str(word.get("text", "")) for word in words
    ).strip()
    return sliced


def fuse_chunked_results(*, chunked_text_result: dict, timing_result: dict) -> dict:
    """Align each audio chunk locally, then keep one temporal core per chunk."""
    if chunked_text_result.get("source_id") != timing_result.get("source_id"):
        raise ValueError("Chunked text and timing results refer to different audio")
    chunks = _chunk_text_rows(chunked_text_result)
    if not chunks:
        raise ValueError("Chunked text result has no recoverable chunk transcripts")

    emitted: list[dict] = []
    alignment_rows: list[dict] = []
    base: dict | None = None
    for index, chunk in enumerate(chunks):
        timing_slice = _slice_timing_result(
            timing_result,
            start=chunk["start_sec"],
            end=chunk["end_sec"],
        )
        if not _role_tokens(timing_slice):
            alignment_rows.append(
                {"index": chunk["index"], "status": "no_timing_words"}
            )
            continue
        text_slice = {
            "source_id": chunked_text_result["source_id"],
            "model": chunked_text_result.get("model"),
            "transcript": {"text": chunk["text"]},
        }
        aligned = fuse_results(text_result=text_slice, role_result=timing_slice)
        if base is None:
            base = aligned
        words = [
            copy.deepcopy(word)
            for segment in aligned.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
        ]
        core_start = (
            -math.inf
            if index == 0
            else (chunks[index - 1]["end_sec"] + chunk["start_sec"]) / 2.0
        )
        core_end = (
            math.inf
            if index == len(chunks) - 1
            else (chunk["end_sec"] + chunks[index + 1]["start_sec"]) / 2.0
        )
        selected = [
            word
            for word in words
            if float(word.get("start", 0.0))
            + float(word.get("end", word.get("start", 0.0)))
            >= 2.0 * core_start
            and float(word.get("start", 0.0))
            + float(word.get("end", word.get("start", 0.0)))
            < 2.0 * core_end
        ]
        for word in selected:
            word["chunk_index"] = chunk["index"]
            word["chunk_alignment"] = "local_timing_core"
        emitted.extend(selected)
        alignment_rows.append(
            {
                "index": chunk["index"],
                "status": "aligned",
                "input_word_count": len(_text_tokens(chunk["text"])),
                "aligned_word_count": len(words),
                "selected_core_word_count": len(selected),
                "exact_token_ratio": aligned.get("alignment", {}).get(
                    "exact_token_ratio", 0.0
                ),
                "core_start": None if math.isinf(core_start) else round(core_start, 3),
                "core_end": None if math.isinf(core_end) else round(core_end, 3),
            }
        )

    if base is None or not emitted:
        raise ValueError("Chunk-local alignment produced no transcript words")
    normalize_count = _normalize_sequential_word_timings(emitted)
    base["transcript"]["segments"] = _segments_from_words(emitted)
    base["transcript"]["text"] = " ".join(
        str(word.get("text", "")) for word in emitted
    ).strip()
    base["model"] = (
        f"{chunked_text_result.get('model')}+chunk-local+{timing_result.get('model')}"
    )
    base["derived_from_model"] = chunked_text_result.get("model")
    base["alignment"] = {
        "strategy": "chunk_local_timing_core_v1",
        "chunk_count": len(chunks),
        "completed_chunk_count": sum(
            row.get("status") == "aligned" for row in alignment_rows
        ),
        "text_token_count": len(emitted),
        "timing_overlap_normalized_count": normalize_count,
        "chunks": alignment_rows,
        "status": "review_required",
    }
    base["chunking"] = copy.deepcopy(chunked_text_result.get("chunking", {}))
    base["summary"]["word_count"] = len(emitted)
    base["summary"]["accuracy_status"] = "awaiting_human_reference"
    return base


def run(
    *, text_result_path: str | Path, role_result_path: str | Path, output_path: str | Path
) -> dict:
    text_result = json.loads(Path(text_result_path).read_text(encoding="utf-8"))
    role_result = json.loads(Path(role_result_path).read_text(encoding="utf-8"))
    result = fuse_results(text_result=text_result, role_result=role_result)
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def add_result_to_review_packet(
    *, result_path: str | Path, packet_dir: str | Path, call_id: str, label: str
) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    if result.get("provider") not in {"hybrid", "hybrid_role_consensus"}:
        raise ValueError("Result is not a hybrid prediction")
    packet_root = Path(packet_dir).resolve()
    manifest_path = packet_root / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    call = next(
        (item for item in manifest.get("calls", []) if item.get("call_id") == call_id),
        None,
    )
    if call is None or call.get("source_id") != result.get("source_id"):
        raise ValueError("Hybrid result does not match review call")
    segments = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "role": segment.get("role", "unknown"),
            "text": segment.get("text", ""),
        }
        for segment in result.get("transcript", {}).get("segments", [])
    ]
    call.setdefault("candidates", {})[label] = segments
    call.setdefault("candidate_role_identity", {})[label] = result["role_identity"]
    selection = result.get("selection", {})
    adjudication = result.get("adjudication_summary", {})
    if selection or adjudication:
        call.setdefault("candidate_metadata", {})[label] = {
            "primary_model": selection.get("primary_model"),
            "selected_models": selection.get("selected_models", []),
            "excluded_models": selection.get("excluded_models", []),
            "applied_change_count": adjudication.get("applied_change_count", 0),
            "review_region_count": adjudication.get(
                "review_region_count",
                adjudication.get("unresolved_region_count", 0),
            ),
            "sequence_match_ratio": result.get("alignment", {}).get(
                "sequence_match_ratio"
            ),
            "accuracy_status": result.get("summary", {}).get("accuracy_status"),
        }
    manifest["model_names"] = [
        name for name in manifest.get("model_names", []) if name != label
    ] + [label]
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return {"call_id": call_id, "label": label, "segment_count": len(segments)}
