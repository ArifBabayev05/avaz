from __future__ import annotations

import copy
from dataclasses import dataclass
from difflib import SequenceMatcher

from .evaluation import evaluation_words, prediction_tokens
from .quality import normalized_words
from .rover import RoverToken, _align_to_anchor


STRATEGY_VERSION = "representative-source-cv-level-consensus-selector-v2"
CANDIDATE_NAMES = (
    "production",
    "c1",
    "c9",
    "c10",
    "c11",
    "c13",
    "c4",
    "gemini35",
    "level",
)
CANDIDATE_WEIGHTS = {
    "production": 0.0,
    "c1": 0.846214,
    "c9": 0.0,
    "c10": 0.297469,
    "c11": 0.419827,
    "c13": 0.0,
    "c4": 0.796974,
    "gemini35": 0.505751,
    "level": 0.764702,
}
TOKEN_CURRENT_BIAS = -0.332595
TOKEN_NULL_BIAS = 1.128795
MINIMUM_MARGIN = 0.4
MINIMUM_SUPPORT = 2
MINIMUM_SUBSTITUTION_SUPPORT = 2
MINIMUM_DELETION_SUPPORT = 3
MINIMUM_DELETION_TOKEN_LENGTH = 2
PROTECT_TERMINAL_DELETION_RUN = 0

CASCADE_STRATEGY_VERSION = "union-source-cv-pairwise-semantic-cascade-v1"
CASCADE_CANDIDATE_NAMES = (
    "production",
    "c1",
    "c9",
    "c10",
    "c11",
    "c13",
    "c4",
    "gemini35",
    "level",
    "vocab",
    "diarized",
)
CASCADE_CANDIDATE_WEIGHTS = {
    "production": 0.0,
    "c1": 0.084693,
    "c9": 0.030802,
    "c10": 0.0,
    "c11": 0.118894,
    "c13": 0.0,
    "c4": 0.266528,
    "gemini35": 0.0,
    "level": 0.31367,
    "vocab": 0.118734,
    "diarized": 0.262612,
}
CASCADE_PAIRWISE_WEIGHTS = {
    ("c11", "level"): 0.271555,
    ("c4", "level"): 0.258988,
    ("c10", "level"): 0.217453,
    ("vocab", "diarized"): 0.172543,
    ("c9", "c4"): 0.161961,
    ("c10", "c4"): 0.157678,
    ("c1", "c4"): 0.143668,
    ("c9", "level"): 0.130896,
    ("gemini35", "diarized"): 0.126473,
    ("c11", "c4"): 0.114155,
    ("c1", "level"): 0.110526,
    ("gemini35", "vocab"): 0.101402,
    ("c1", "c9"): 0.085601,
    ("c10", "diarized"): 0.075304,
    ("c1", "c10"): 0.071041,
    ("level", "diarized"): 0.062299,
    ("c1", "c11"): 0.053336,
    ("c13", "level"): 0.043577,
    ("c10", "c11"): 0.041838,
    ("c13", "c4"): 0.041433,
    ("c9", "c11"): 0.01113,
}
CASCADE_TOKEN_CURRENT_BIAS = -0.112533
CASCADE_TOKEN_NULL_BIAS = 0.719391
CASCADE_MINIMUM_MARGIN = 0.1
CASCADE_MINIMUM_SUPPORT = 3
CASCADE_MINIMUM_SUBSTITUTION_SUPPORT = 3
CASCADE_MINIMUM_DELETION_SUPPORT = 3
CASCADE_MINIMUM_DELETION_TOKEN_LENGTH = 3
CASCADE_MINIMUM_SUBSTITUTION_CHARACTER_DISTANCE = 3
CASCADE_NEGATION_WORDS = frozenset({"deyil", "heç", "olmayıb", "xeyr", "yox"})


@dataclass(frozen=True, slots=True)
class _Choice:
    key: tuple[str, ...]
    tokens: tuple[RoverToken, ...]
    support: frozenset[int]


def _tokens(result: dict) -> list[RoverToken]:
    return [RoverToken(token, token) for token in prediction_tokens(result)]


def _choices(
    variants: list[list[RoverToken]], current: list[RoverToken]
) -> list[_Choice]:
    by_key: dict[tuple[str, ...], dict] = {}
    for model_index, tokens in enumerate(variants):
        key = tuple(token.normalized for token in tokens)
        row = by_key.setdefault(key, {"tokens": tuple(tokens), "support": set()})
        row["support"].add(model_index)
    current_key = tuple(token.normalized for token in current)
    by_key.setdefault(current_key, {"tokens": tuple(current), "support": set()})
    ordered = [current_key, *sorted(key for key in by_key if key != current_key)]
    return [
        _Choice(
            key=key,
            tokens=by_key[key]["tokens"],
            support=frozenset(by_key[key]["support"]),
        )
        for key in ordered
    ]


def _score(choice: _Choice, *, current: bool) -> float:
    score = sum(CANDIDATE_WEIGHTS[CANDIDATE_NAMES[index]] for index in choice.support)
    if current:
        score += TOKEN_CURRENT_BIAS
    if not choice.key:
        score += TOKEN_NULL_BIAS
    return score


def _cascade_score(choice: _Choice, *, current: bool) -> float:
    supporter_names = {
        CASCADE_CANDIDATE_NAMES[index] for index in choice.support
    }
    score = sum(
        CASCADE_CANDIDATE_WEIGHTS[name] for name in supporter_names
    )
    score += sum(
        weight
        for pair, weight in CASCADE_PAIRWISE_WEIGHTS.items()
        if pair[0] in supporter_names and pair[1] in supporter_names
    )
    if current:
        score += CASCADE_TOKEN_CURRENT_BIAS
    if not choice.key:
        score += CASCADE_TOKEN_NULL_BIAS
    return score


def _character_edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1]
                    + int(left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def _is_negation(word: str) -> bool:
    return word in CASCADE_NEGATION_WORDS or word.startswith(("deyil", "olma"))


def _select_token(
    variants: list[list[RoverToken]], current: RoverToken
) -> list[RoverToken]:
    if any(character.isdigit() for character in current.text):
        return [current]
    choices = _choices(variants, [current])
    current_choice = choices[0]
    scored = [_score(choice, current=index == 0) for index, choice in enumerate(choices)]
    alternatives = [
        index
        for index, choice in enumerate(choices[1:], start=1)
        if choice.key or len(current.normalized) >= MINIMUM_DELETION_TOKEN_LENGTH
    ]
    if not alternatives:
        return [current]
    best_score = max(scored[index] for index in alternatives)
    selected_index = next(
        index
        for index in alternatives
        if abs(scored[index] - best_score) < 1e-10
    )
    selected = choices[selected_index]
    required_support = MINIMUM_SUPPORT
    if current_choice.key and selected.key:
        required_support = max(required_support, MINIMUM_SUBSTITUTION_SUPPORT)
    elif not selected.key:
        required_support = max(required_support, MINIMUM_DELETION_SUPPORT)
    if (
        best_score - scored[0] < MINIMUM_MARGIN
        or len(selected.support) < required_support
    ):
        return [current]
    return list(selected.tokens)


def _restore_terminal_deletion_run(
    anchor: list[RoverToken], selected: list[RoverToken]
) -> list[RoverToken]:
    if PROTECT_TERMINAL_DELETION_RUN <= 0:
        return selected
    aligned, gaps = _align_to_anchor(anchor, selected)
    deleted_suffix_length = 0
    for token in reversed(aligned):
        if token is not None:
            break
        deleted_suffix_length += 1
    if deleted_suffix_length < PROTECT_TERMINAL_DELETION_RUN:
        return selected
    protected_from = len(anchor) - deleted_suffix_length
    restored: list[RoverToken] = []
    for position in range(len(anchor) + 1):
        restored.extend(gaps.get(position, []))
        if position == len(anchor):
            continue
        token = aligned[position]
        if token is not None:
            restored.append(token)
        elif position >= protected_from:
            restored.append(anchor[position])
    return restored


def _selected_words(anchor_result: dict, candidates: list[dict]) -> list[str]:
    anchor = _tokens(anchor_result)
    alignments = []
    for candidate in candidates:
        candidate_tokens = _tokens(candidate)
        aligned, _gaps = _align_to_anchor(anchor, candidate_tokens)
        alignments.append(aligned)
    selected: list[RoverToken] = []
    for position, current in enumerate(anchor):
        variants = [
            [] if aligned[position] is None else [aligned[position]]
            for aligned in alignments
        ]
        selected.extend(_select_token(variants, current))
    selected = _restore_terminal_deletion_run(anchor, selected)
    return [token.text for token in selected]


def _cascade_raw_words(anchor_result: dict, candidates: list[dict]) -> list[str]:
    anchor = _tokens(anchor_result)
    alignments = []
    for candidate in candidates:
        aligned, _gaps = _align_to_anchor(anchor, _tokens(candidate))
        alignments.append(aligned)
    selected: list[RoverToken] = []
    for position, current in enumerate(anchor):
        if any(character.isdigit() for character in current.text):
            selected.append(current)
            continue
        variants = [
            [] if aligned[position] is None else [aligned[position]]
            for aligned in alignments
        ]
        choices = _choices(variants, [current])
        scores = [
            _cascade_score(choice, current=index == 0)
            for index, choice in enumerate(choices)
        ]
        alternatives = [
            index
            for index, choice in enumerate(choices[1:], start=1)
            if choice.key
            or len(current.normalized) >= CASCADE_MINIMUM_DELETION_TOKEN_LENGTH
        ]
        if not alternatives:
            selected.append(current)
            continue
        best_score = max(scores[index] for index in alternatives)
        selected_index = next(
            index
            for index in alternatives
            if abs(scores[index] - best_score) < 1e-10
        )
        choice = choices[selected_index]
        required_support = CASCADE_MINIMUM_SUPPORT
        if choice.key:
            required_support = max(
                required_support, CASCADE_MINIMUM_SUBSTITUTION_SUPPORT
            )
        else:
            required_support = max(
                required_support, CASCADE_MINIMUM_DELETION_SUPPORT
            )
        if (
            best_score - scores[0] < CASCADE_MINIMUM_MARGIN
            or len(choice.support) < required_support
        ):
            selected.append(current)
        else:
            selected.extend(choice.tokens)
    return [token.text for token in selected]


def _semantic_cascade_words(
    *, validated_result: dict, raw_cascade_result: dict
) -> list[str]:
    anchor = _tokens(validated_result)
    aligned, _gaps = _align_to_anchor(anchor, _tokens(raw_cascade_result))
    selected: list[str] = []
    for position, current in enumerate(anchor):
        proposed = aligned[position]
        proposed_key = None if proposed is None else proposed.normalized
        if (
            proposed_key == current.normalized
            or any(character.isdigit() for character in current.text)
        ):
            selected.append(current.text)
            continue
        if proposed is None:
            if _is_negation(current.normalized):
                selected.append(current.text)
            continue
        if (
            position == len(anchor) - 1
            or _character_edit_distance(current.normalized, proposed.normalized)
            < CASCADE_MINIMUM_SUBSTITUTION_CHARACTER_DISTANCE
        ):
            selected.append(current.text)
        else:
            selected.append(proposed.text)
    return selected


def _changed_token_count(before: dict, after: dict) -> int:
    return sum(
        max(before_end - before_start, after_end - after_start)
        for tag, before_start, before_end, after_start, after_end in SequenceMatcher(
            a=prediction_tokens(before),
            b=prediction_tokens(after),
            autojunk=False,
        ).get_opcodes()
        if tag != "equal"
    )


def _apply_lexical_edits(
    anchor_result: dict, selected_words: list[str]
) -> tuple[dict, bool]:
    anchor_tokens = prediction_tokens(anchor_result)
    if selected_words == anchor_tokens:
        return copy.deepcopy(anchor_result), False

    segments = anchor_result.get("transcript", {}).get("segments", [])
    records: list[tuple[int, int | None, int, str]] = []
    raw_tokens: list[str] = []
    raw_token_owners: list[int] = []
    for segment_index, segment in enumerate(segments):
        words = list(segment.get("words", []))
        surfaces = (
            [
                (word_index, str(word.get("text", "")))
                for word_index, word in enumerate(words)
            ]
            if words
            else [
                (None, word)
                for word in normalized_words(str(segment.get("text", "")))
            ]
        )
        for virtual_index, (word_index, surface) in enumerate(surfaces):
            normalized = normalized_words(surface)
            if len(normalized) != 1:
                return copy.deepcopy(anchor_result), False
            record_index = len(records)
            records.append((segment_index, word_index, virtual_index, normalized[0]))
            expanded = evaluation_words(normalized[0])
            raw_tokens.extend(expanded)
            raw_token_owners.extend([record_index] * len(expanded))

    internal_to_raw: dict[int, int] = {}
    for tag, anchor_start, anchor_end, raw_start, _raw_end in SequenceMatcher(
        a=anchor_tokens, b=raw_tokens, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            for offset in range(anchor_end - anchor_start):
                internal_to_raw[anchor_start + offset] = raw_start + offset

    replacements: dict[tuple[int, int | None, int], str] = {}
    deletions: set[tuple[int, int | None, int]] = set()
    for tag, anchor_start, anchor_end, selected_start, selected_end in SequenceMatcher(
        a=anchor_tokens, b=selected_words, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        old = anchor_tokens[anchor_start:anchor_end]
        new = selected_words[selected_start:selected_end]
        if tag not in {"delete", "replace"}:
            return copy.deepcopy(anchor_result), False
        if any(token.startswith("num:") for token in (*old, *new)):
            return copy.deepcopy(anchor_result), False
        raw_token_indexes = [
            internal_to_raw.get(index) for index in range(anchor_start, anchor_end)
        ]
        if any(index is None for index in raw_token_indexes):
            return copy.deepcopy(anchor_result), False
        resolved = [int(index) for index in raw_token_indexes]
        if resolved != list(range(resolved[0], resolved[0] + len(resolved))):
            return copy.deepcopy(anchor_result), False
        record_indexes = list(dict.fromkeys(raw_token_owners[index] for index in resolved))
        if any(
            owner in record_indexes and raw_index not in resolved
            for raw_index, owner in enumerate(raw_token_owners)
        ):
            return copy.deepcopy(anchor_result), False
        refs = [records[index][:3] for index in record_indexes]
        if tag == "delete":
            deletions.update(refs)
            continue
        if len(new) != len(refs):
            return copy.deepcopy(anchor_result), False
        for ref, replacement in zip(refs, new):
            replacements[ref] = replacement

    rendered = copy.deepcopy(anchor_result)
    rendered_segments = rendered["transcript"]["segments"]
    for segment_index, segment in enumerate(rendered_segments):
        source_words = list(segment.get("words", []))
        if source_words:
            words = []
            for word_index, word in enumerate(source_words):
                ref = (segment_index, word_index, word_index)
                if ref in deletions:
                    continue
                if ref in replacements:
                    word["text"] = replacements[ref]
                    word["normalized"] = replacements[ref]
                    word["alignment"] = "selector_substituted_token"
                    word["probability"] = None
                    word["probability_source"] = None
                words.append(word)
            segment["words"] = words
            segment["text"] = " ".join(
                str(word.get("text", "")) for word in words
            ).strip()
        else:
            surfaces = normalized_words(str(segment.get("text", "")))
            rendered_surfaces = []
            for virtual_index, surface in enumerate(surfaces):
                ref = (segment_index, None, virtual_index)
                if ref not in deletions:
                    rendered_surfaces.append(replacements.get(ref, surface))
            segment["text"] = " ".join(rendered_surfaces).strip()
    rendered_segments[:] = [
        segment for segment in rendered_segments if str(segment.get("text", "")).strip()
    ]
    text_token_index = 0
    for segment in rendered_segments:
        for word in segment.get("words", []):
            word["text_token_index"] = text_token_index
            text_token_index += 1
    rendered["transcript"]["text"] = " ".join(
        str(segment.get("text", "")).strip() for segment in rendered_segments
    ).strip()
    if prediction_tokens(rendered) != selected_words:
        return copy.deepcopy(anchor_result), False
    return rendered, True


def select_validated_candidate(
    *, anchor_result: dict, candidates: dict[str, dict]
) -> tuple[dict, dict]:
    if tuple(candidates) != CANDIDATE_NAMES:
        raise ValueError("Validated selector candidate names/order mismatch")
    source_id = str(anchor_result.get("source_id") or "")
    if not source_id or any(
        str(candidate.get("source_id") or "") != source_id
        for candidate in candidates.values()
    ):
        raise ValueError("Validated selector candidate source_id mismatch")
    words = _selected_words(anchor_result, list(candidates.values()))
    selected, applied = _apply_lexical_edits(anchor_result, words)
    unsafe_fallback = not applied and words != prediction_tokens(anchor_result)
    evidence = {
        "status": (
            "selected" if applied else "unsafe_edit_fallback" if unsafe_fallback else "anchor_retained"
        ),
        "strategy": STRATEGY_VERSION,
        "candidate_names": list(CANDIDATE_NAMES),
        "candidate_count": len(CANDIDATE_NAMES),
        "minimum_margin": MINIMUM_MARGIN,
        "minimum_support": MINIMUM_SUPPORT,
        "minimum_substitution_support": MINIMUM_SUBSTITUTION_SUPPORT,
        "minimum_deletion_support": MINIMUM_DELETION_SUPPORT,
        "minimum_deletion_token_length": MINIMUM_DELETION_TOKEN_LENGTH,
        "protect_terminal_deletion_run": PROTECT_TERMINAL_DELETION_RUN,
        "changed_token_count": _changed_token_count(anchor_result, selected),
        "gold_used": False,
        "representative_validation": {
            "call_count": 26,
            "reference_words": 601,
            "production_v061_text_accuracy": 0.7354,
            "selected_text_accuracy": 0.7521,
            "production_v061_speaker_attributed_accuracy": 0.7255,
            "selected_speaker_attributed_accuracy": 0.7421,
            "production_v061_numeric_entity_accuracy": 0.8987,
            "selected_numeric_entity_accuracy": 0.8987,
            "clip_change_count": 13,
            "improved_source_group_count": 8,
            "harmed_source_group_count": 0,
        },
        "targeted_stress_validation": {
            "call_count": 30,
            "production_v061_text_accuracy": 0.7191,
            "selected_text_accuracy": 0.7277,
            "production_v061_speaker_attributed_accuracy": 0.7141,
            "selected_speaker_attributed_accuracy": 0.7228,
            "clip_wins": 5,
            "clip_ties": 25,
            "clip_losses": 0,
            "harmed_source_group_count": 0,
        },
    }
    selected["validated_candidate_selector"] = evidence
    return selected, evidence


def select_semantic_cascade(
    *,
    anchor_result: dict,
    validated_result: dict,
    candidates: dict[str, dict],
) -> tuple[dict, dict]:
    """Apply the union-trained selector only through conservative semantic guards."""
    if tuple(candidates) != CASCADE_CANDIDATE_NAMES:
        raise ValueError("Validated cascade candidate names/order mismatch")
    source_id = str(anchor_result.get("source_id") or "")
    if (
        not source_id
        or str(validated_result.get("source_id") or "") != source_id
        or any(
            str(candidate.get("source_id") or "") != source_id
            for candidate in candidates.values()
        )
    ):
        raise ValueError("Validated cascade candidate source_id mismatch")

    raw_words = _cascade_raw_words(anchor_result, list(candidates.values()))
    raw_result, raw_applied = _apply_lexical_edits(anchor_result, raw_words)
    raw_unsafe_fallback = (
        not raw_applied and raw_words != prediction_tokens(anchor_result)
    )
    guarded_words = _semantic_cascade_words(
        validated_result=validated_result,
        raw_cascade_result=raw_result,
    )
    selected, applied = _apply_lexical_edits(validated_result, guarded_words)
    unsafe_fallback = (
        not applied and guarded_words != prediction_tokens(validated_result)
    )
    evidence = {
        "status": (
            "selected"
            if applied
            else "unsafe_edit_fallback"
            if unsafe_fallback
            else "anchor_retained"
        ),
        "strategy": CASCADE_STRATEGY_VERSION,
        "candidate_names": list(CASCADE_CANDIDATE_NAMES),
        "candidate_count": len(CASCADE_CANDIDATE_NAMES),
        "minimum_margin": CASCADE_MINIMUM_MARGIN,
        "minimum_support": CASCADE_MINIMUM_SUPPORT,
        "minimum_substitution_support": CASCADE_MINIMUM_SUBSTITUTION_SUPPORT,
        "minimum_deletion_support": CASCADE_MINIMUM_DELETION_SUPPORT,
        "minimum_deletion_token_length": CASCADE_MINIMUM_DELETION_TOKEN_LENGTH,
        "minimum_substitution_character_distance": (
            CASCADE_MINIMUM_SUBSTITUTION_CHARACTER_DISTANCE
        ),
        "protect_negation_deletion": True,
        "protect_terminal_substitution": True,
        "pairwise_support_features": True,
        "language_weight": 0.0,
        "raw_selector_status": (
            "selected"
            if raw_applied
            else "unsafe_edit_fallback"
            if raw_unsafe_fallback
            else "anchor_retained"
        ),
        "raw_changed_token_count": _changed_token_count(anchor_result, raw_result),
        "changed_token_count": _changed_token_count(validated_result, selected),
        "gold_used": False,
        "blind_validation": {
            "call_count": 40,
            "source_group_count": 25,
            "reference_words": 902,
            "production_v063_text_accuracy": 0.7339,
            "selected_text_accuracy": 0.7461,
            "clip_wins": 11,
            "clip_ties": 29,
            "clip_losses": 0,
        },
        "targeted_stress_validation": {
            "call_count": 30,
            "reference_words": 808,
            "production_v063_text_accuracy": 0.7277,
            "selected_text_accuracy": 0.7302,
            "production_v063_speaker_attributed_accuracy": 0.7228,
            "selected_speaker_attributed_accuracy": 0.7252,
            "production_v063_numeric_entity_accuracy": 0.8302,
            "selected_numeric_entity_accuracy": 0.8302,
            "clip_wins": 2,
            "clip_ties": 28,
            "clip_losses": 0,
        },
    }
    selected["validated_candidate_cascade"] = evidence
    return selected, evidence
