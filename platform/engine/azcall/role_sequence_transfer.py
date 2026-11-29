from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .hybrid_stt import _global_alignment
from .quality import AZ_WORD_PATTERN, normalize_word


VALID_ROLES = {"operator", "customer", "system", "unknown"}


def _tokens(result: dict) -> list[dict]:
    rendered: list[dict] = []
    for segment in result.get("transcript", {}).get("segments", []) or []:
        role = str(segment.get("role", "unknown")).lower()
        if role not in VALID_ROLES:
            role = "unknown"
        for match in AZ_WORD_PATTERN.finditer(str(segment.get("text", ""))):
            rendered.append(
                {
                    "text": match.group(0),
                    "normalized": normalize_word(match.group(0)),
                    "role": role,
                }
            )
    return rendered


def transfer_role_sequence(*, text_result: dict, role_result: dict) -> dict:
    """Transfer role labels by lexical sequence while preserving selected text."""
    if text_result.get("source_id") != role_result.get("source_id"):
        raise ValueError("Text and role results refer to different audio")
    target = _tokens(text_result)
    source = _tokens(role_result)
    if not target or not source:
        raise ValueError("Text and role results must contain segmented words")

    mapping, exact_count = _global_alignment(target, source)
    aligned_roles: list[str | None] = []
    for source_index in mapping:
        if source_index is None or source[source_index]["role"] == "unknown":
            aligned_roles.append(None)
        else:
            aligned_roles.append(str(source[source_index]["role"]))
    transferred = 0
    neighbor_transferred = 0
    fallback = 0
    for index, aligned_role in enumerate(aligned_roles):
        if aligned_role is not None:
            target[index]["role"] = aligned_role
            transferred += 1
            continue
        left = next(
            (
                (index - candidate, aligned_roles[candidate])
                for candidate in range(index - 1, max(-1, index - 3), -1)
                if aligned_roles[candidate] is not None
            ),
            None,
        )
        right = next(
            (
                (candidate - index, aligned_roles[candidate])
                for candidate in range(index + 1, min(len(target), index + 3))
                if aligned_roles[candidate] is not None
            ),
            None,
        )
        neighbor_role = None
        if left and right and left[1] == right[1]:
            neighbor_role = left[1]
        elif left and not right:
            neighbor_role = left[1]
        elif right and not left:
            neighbor_role = right[1]
        if neighbor_role is None:
            fallback += 1
            continue
        target[index]["role"] = str(neighbor_role)
        neighbor_transferred += 1

    segments: list[dict] = []
    mixed_role_segment_count = 0
    cursor = 0
    for raw_segment in text_result.get("transcript", {}).get("segments", []) or []:
        item = deepcopy(raw_segment)
        count = len(list(AZ_WORD_PATTERN.finditer(str(item.get("text", "")))))
        segment_tokens = target[cursor : cursor + count]
        cursor += count
        role_counts = Counter(
            token["role"] for token in segment_tokens if token["role"] != "unknown"
        )
        if role_counts:
            role = role_counts.most_common(1)[0][0]
            mixed_role_segment_count += len(role_counts) > 1
        else:
            role = str(item.get("role", "unknown")).lower()
            if role not in VALID_ROLES:
                role = "unknown"
        item["role"] = role
        item["speaker"] = role
        segments.append(item)

    result = deepcopy(text_result)
    result["benchmark_type"] = "gold_free_lexical_role_sequence_transfer"
    result["provider"] = "local_role_sequence_transfer"
    result["model"] = (
        f"{text_result.get('model', 'text')}+"
        f"{role_result.get('model', 'roles')}-role-sequence-v1"
    )
    original_text = str(text_result.get("transcript", {}).get("text", "")).strip()
    result.setdefault("transcript", {})["segments"] = segments
    result["transcript"]["text"] = original_text or " ".join(
        token["text"] for token in target
    )
    result["role_sequence_transfer"] = {
        "strategy": "lexical_global_alignment_v1",
        "text_model": str(text_result.get("model", "unknown")),
        "role_model": str(role_result.get("model", "unknown")),
        "word_count": len(target),
        "transferred_word_count": transferred,
        "neighbor_transferred_word_count": neighbor_transferred,
        "fallback_word_count": fallback,
        "exact_alignment_count": exact_count,
        "mixed_role_segment_count": mixed_role_segment_count,
        "gold_used": False,
        "promotion_allowed": False,
    }
    return result
