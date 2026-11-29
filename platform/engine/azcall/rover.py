from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .evaluation import evaluation_words
from .quality import AZ_WORD_PATTERN, normalize_word


@dataclass(frozen=True)
class RoverToken:
    text: str
    normalized: str


def tokenize(text: str) -> list[RoverToken]:
    return [
        RoverToken(match.group(0), normalize_word(match.group(0)))
        for match in AZ_WORD_PATTERN.finditer(text)
    ]


def align_token_confidences(
    text: str,
    word_confidences: Sequence[tuple[str, float | None]],
) -> tuple[list[float | None], bool]:
    """Align provider word probabilities to this module's tokenization."""
    target = tokenize(text)
    source_tokens: list[RoverToken] = []
    source_confidences: list[float | None] = []
    for word_text, confidence in word_confidences:
        if confidence is not None and not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence values must be between zero and one")
        for token in tokenize(word_text):
            source_tokens.append(token)
            source_confidences.append(confidence)
    if not source_tokens:
        return [None] * len(target), False

    indexed_target = [
        RoverToken(str(index), token.normalized) for index, token in enumerate(target)
    ]
    indexed_source = [
        RoverToken(str(index), token.normalized)
        for index, token in enumerate(source_tokens)
    ]
    aligned, _gaps = _align_to_anchor(indexed_target, indexed_source)
    confidences = [
        None if token is None else source_confidences[int(token.text)]
        for token in aligned
    ]
    exact = [token.normalized for token in target] == [
        token.normalized for token in source_tokens
    ]
    return confidences, exact


def _align_to_anchor(
    anchor: Sequence[RoverToken], candidate: Sequence[RoverToken]
) -> tuple[list[RoverToken | None], dict[int, list[RoverToken]]]:
    rows = len(anchor) + 1
    columns = len(candidate) + 1
    costs = [[0] * columns for _ in range(rows)]
    moves = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        moves[row][0] = "delete"
    for column in range(1, columns):
        costs[0][column] = column
        moves[0][column] = "insert"
    for row in range(1, rows):
        for column in range(1, columns):
            if anchor[row - 1].normalized == candidate[column - 1].normalized:
                costs[row][column] = costs[row - 1][column - 1]
                moves[row][column] = "equal"
                continue
            choices = (
                (costs[row - 1][column - 1] + 1, 0, "replace"),
                (costs[row - 1][column] + 1, 1, "delete"),
                (costs[row][column - 1] + 1, 2, "insert"),
            )
            cost, _priority, move = min(choices)
            costs[row][column] = cost
            moves[row][column] = move

    aligned: list[RoverToken | None] = [None] * len(anchor)
    reverse_gaps: dict[int, list[RoverToken]] = defaultdict(list)
    row, column = len(anchor), len(candidate)
    while row or column:
        move = moves[row][column]
        if move in {"equal", "replace"}:
            aligned[row - 1] = candidate[column - 1]
            row -= 1
            column -= 1
        elif move == "delete":
            row -= 1
        elif move == "insert":
            reverse_gaps[row].append(candidate[column - 1])
            column -= 1
        else:
            raise RuntimeError("ROVER alignment backtrace failed")
    gaps = {position: list(reversed(tokens)) for position, tokens in reverse_gaps.items()}
    return aligned, gaps


def _winner(
    values: Sequence[RoverToken | None],
    weights: Sequence[float],
    *,
    preferred: RoverToken | None,
) -> RoverToken | None:
    scores: dict[str | None, float] = defaultdict(float)
    representatives: dict[str, RoverToken] = {}
    for token, weight in zip(values, weights):
        key = None if token is None else token.normalized
        scores[key] += weight
        if token is not None:
            representatives.setdefault(key, token)
    best_score = max(scores.values())
    winners = {key for key, score in scores.items() if score == best_score}
    preferred_key = None if preferred is None else preferred.normalized
    if preferred_key in winners:
        return preferred
    if None in winners:
        return None
    key = sorted(str(item) for item in winners)[0]
    return representatives[key]


def _sequence_distance(
    left: Sequence[RoverToken], right: Sequence[RoverToken]
) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_token in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_token in enumerate(right, start=1):
            current.append(
                min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1]
                    + int(left_token.normalized != right_token.normalized),
                )
            )
        previous = current
    return previous[-1]


def _medoid_index(
    sequences: Sequence[Sequence[RoverToken]],
    weights: Sequence[float],
    preferred_index: int,
) -> int:
    nonempty = [index for index, sequence in enumerate(sequences) if sequence]
    if not nonempty:
        raise ValueError("Cannot select an anchor from empty ROVER sequences")

    def score(index: int) -> tuple[float, int, float, int]:
        anchor = sequences[index]
        distance = 0.0
        for candidate, weight in zip(sequences, weights):
            normalizer = max(len(anchor), len(candidate), 1)
            distance += weight * _sequence_distance(anchor, candidate) / normalizer
        return (
            round(distance, 12),
            int(index != preferred_index),
            -weights[index],
            index,
        )

    return min(nonempty, key=score)


def _fuse_sequences(
    sequences: Sequence[Sequence[RoverToken]],
    weights: Sequence[float],
    *,
    preferred_index: int,
    depth: int = 0,
) -> list[RoverToken]:
    if not any(sequences):
        return []
    anchor_index = _medoid_index(sequences, weights, preferred_index)
    anchor = sequences[anchor_index]
    aligned_candidates: list[list[RoverToken | None]] = []
    candidate_gaps: list[dict[int, list[RoverToken]]] = []
    for candidate in sequences:
        aligned, gaps = _align_to_anchor(anchor, candidate)
        aligned_candidates.append(aligned)
        candidate_gaps.append(gaps)

    output: list[RoverToken] = []
    for position in range(len(anchor) + 1):
        gap_sequences = [gaps.get(position, []) for gaps in candidate_gaps]
        if any(gap_sequences):
            if depth < 8:
                output.extend(
                    _fuse_sequences(
                        gap_sequences,
                        weights,
                        preferred_index=preferred_index,
                        depth=depth + 1,
                    )
                )
            else:
                gap_scores: dict[tuple[str, ...], float] = defaultdict(float)
                representatives: dict[tuple[str, ...], list[RoverToken]] = {}
                for tokens, weight in zip(gap_sequences, weights):
                    key = tuple(token.normalized for token in tokens)
                    gap_scores[key] += weight
                    representatives.setdefault(key, list(tokens))
                winner = max(
                    gap_scores,
                    key=lambda key: (gap_scores[key], key == (), key),
                )
                output.extend(representatives[winner])
        if position == len(anchor):
            continue
        values = [aligned[position] for aligned in aligned_candidates]
        preferred = aligned_candidates[preferred_index][position]
        winner = _winner(values, weights, preferred=preferred)
        if winner is not None:
            output.append(winner)
    return output


def fuse(
    texts: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    primary_index: int = 0,
) -> list[RoverToken]:
    if len(texts) < 2:
        raise ValueError("ROVER requires at least two transcripts")
    if primary_index < 0 or primary_index >= len(texts):
        raise ValueError("primary_index is out of range")
    resolved_weights = list(weights or [1.0] * len(texts))
    if len(resolved_weights) != len(texts) or any(weight <= 0 for weight in resolved_weights):
        raise ValueError("ROVER weights must be positive and match transcript count")
    candidates = [tokenize(text) for text in texts]
    if any(not candidate for candidate in candidates):
        raise ValueError("Every ROVER transcript must contain words")
    anchor = candidates[primary_index]
    aligned_candidates = []
    candidate_gaps = []
    for candidate in candidates:
        aligned, gaps = _align_to_anchor(anchor, candidate)
        aligned_candidates.append(aligned)
        candidate_gaps.append(gaps)

    output: list[RoverToken] = []
    for position in range(len(anchor) + 1):
        gap_values: dict[tuple[str, ...], float] = defaultdict(float)
        gap_representatives: dict[tuple[str, ...], list[RoverToken]] = {}
        for gaps, weight in zip(candidate_gaps, resolved_weights):
            tokens = gaps.get(position, [])
            key = tuple(token.normalized for token in tokens)
            gap_values[key] += weight
            gap_representatives.setdefault(key, tokens)
        best_gap_score = max(gap_values.values())
        best_gap_keys = [key for key, score in gap_values.items() if score == best_gap_score]
        if len(best_gap_keys) == 1 and best_gap_keys[0]:
            output.extend(gap_representatives[best_gap_keys[0]])
        if position == len(anchor):
            continue
        values = [aligned[position] for aligned in aligned_candidates]
        winner = _winner(
            values,
            resolved_weights,
            preferred=aligned_candidates[primary_index][position],
        )
        if winner is not None:
            output.append(winner)
    return output


def fuse_confidence_weighted(
    texts: Sequence[str],
    token_confidences: Sequence[Sequence[float | None]],
    *,
    weights: Sequence[float] | None = None,
    primary_index: int = 0,
    default_confidence: float = 0.9,
    confidence_floor: float = 0.0,
    confidence_exponent: float = 1.0,
    null_confidence: float = 1.0,
) -> list[RoverToken]:
    """Fuse transcripts while discounting uncertain provider words.

    Confidence values are provider probabilities aligned one-to-one with the
    tokens returned by :func:`tokenize`. ``None`` is useful for providers that
    do not expose token probabilities.
    """
    if len(texts) < 2:
        raise ValueError("ROVER requires at least two transcripts")
    if primary_index < 0 or primary_index >= len(texts):
        raise ValueError("primary_index is out of range")
    resolved_weights = list(weights or [1.0] * len(texts))
    if len(resolved_weights) != len(texts) or any(
        weight <= 0 for weight in resolved_weights
    ):
        raise ValueError("ROVER weights must be positive and match transcript count")
    if len(token_confidences) != len(texts):
        raise ValueError("Confidence rows must match transcript count")
    if not 0.0 <= confidence_floor <= 1.0:
        raise ValueError("confidence_floor must be between zero and one")
    if confidence_exponent <= 0:
        raise ValueError("confidence_exponent must be positive")
    if not 0.0 <= default_confidence <= 1.0:
        raise ValueError("default_confidence must be between zero and one")
    if not 0.0 <= null_confidence <= 1.0:
        raise ValueError("null_confidence must be between zero and one")

    candidates = [tokenize(text) for text in texts]
    if any(not candidate for candidate in candidates):
        raise ValueError("Every ROVER transcript must contain words")
    for candidate, confidences in zip(candidates, token_confidences):
        if len(candidate) != len(confidences):
            raise ValueError("Confidence values must match tokenized transcript length")
        if any(value is not None and not 0.0 <= value <= 1.0 for value in confidences):
            raise ValueError("Confidence values must be between zero and one")

    def confidence_score(value: float | None) -> float:
        resolved = default_confidence if value is None else value
        return max(confidence_floor, resolved) ** confidence_exponent

    anchor = candidates[primary_index]
    indexed_anchor = [
        RoverToken(str(index), token.normalized) for index, token in enumerate(anchor)
    ]
    aligned_candidates: list[list[RoverToken | None]] = []
    candidate_gaps: list[dict[int, list[RoverToken]]] = []
    aligned_confidence_indexes: list[list[RoverToken | None]] = []
    gap_confidence_indexes: list[dict[int, list[RoverToken]]] = []
    for candidate in candidates:
        aligned, gaps = _align_to_anchor(anchor, candidate)
        aligned_candidates.append(aligned)
        candidate_gaps.append(gaps)
        indexed_candidate = [
            RoverToken(str(index), token.normalized)
            for index, token in enumerate(candidate)
        ]
        aligned_indexes, gap_indexes = _align_to_anchor(
            indexed_anchor, indexed_candidate
        )
        aligned_confidence_indexes.append(aligned_indexes)
        gap_confidence_indexes.append(gap_indexes)

    output: list[RoverToken] = []
    for position in range(len(anchor) + 1):
        gap_scores: dict[tuple[str, ...], float] = defaultdict(float)
        gap_representatives: dict[tuple[str, ...], list[RoverToken]] = {}
        for model_index, (gaps, index_gaps, weight) in enumerate(
            zip(candidate_gaps, gap_confidence_indexes, resolved_weights)
        ):
            tokens = gaps.get(position, [])
            key = tuple(token.normalized for token in tokens)
            if tokens:
                indexes = index_gaps.get(position, [])
                confidences = [
                    token_confidences[model_index][int(index.text)]
                    for index in indexes
                ]
                vote_confidence = sum(map(confidence_score, confidences)) / len(
                    confidences
                )
            else:
                vote_confidence = null_confidence
            gap_scores[key] += weight * vote_confidence
            gap_representatives.setdefault(key, tokens)
        best_gap_score = max(gap_scores.values())
        best_gap_keys = [
            key for key, score in gap_scores.items() if score == best_gap_score
        ]
        preferred_gap = tuple(
            token.normalized
            for token in candidate_gaps[primary_index].get(position, [])
        )
        if preferred_gap in best_gap_keys:
            best_gap_key = preferred_gap
        elif () in best_gap_keys:
            best_gap_key = ()
        else:
            best_gap_key = sorted(best_gap_keys)[0]
        output.extend(gap_representatives[best_gap_key])

        if position == len(anchor):
            continue
        token_scores: dict[str | None, float] = defaultdict(float)
        representatives: dict[str, RoverToken] = {}
        for model_index, (aligned, aligned_indexes, weight) in enumerate(
            zip(
                aligned_candidates,
                aligned_confidence_indexes,
                resolved_weights,
            )
        ):
            token = aligned[position]
            index = aligned_indexes[position]
            key = None if token is None else token.normalized
            if token is None:
                vote_confidence = null_confidence
            else:
                if index is None:
                    raise RuntimeError("Confidence alignment diverged from word alignment")
                vote_confidence = confidence_score(
                    token_confidences[model_index][int(index.text)]
                )
                representatives.setdefault(key, token)
            token_scores[key] += weight * vote_confidence
        best_token_score = max(token_scores.values())
        best_token_keys = {
            key for key, score in token_scores.items() if score == best_token_score
        }
        preferred = aligned_candidates[primary_index][position]
        preferred_key = None if preferred is None else preferred.normalized
        if preferred_key in best_token_keys:
            winner = preferred
        elif None in best_token_keys:
            winner = None
        else:
            winner = representatives[sorted(str(key) for key in best_token_keys)[0]]
        if winner is not None:
            output.append(winner)
    return output


def select_aligned_tokens(
    anchor_text: str,
    candidate_texts: Sequence[str],
    *,
    weights: Sequence[float],
    current_bias: float = 0.0,
    null_bias: float = 0.0,
    protect_numeric: bool = False,
) -> list[RoverToken]:
    """Select supported replacements at anchor positions without adding gaps."""
    if not candidate_texts:
        raise ValueError("At least one selector candidate is required")
    if len(candidate_texts) != len(weights) or any(weight < 0 for weight in weights):
        raise ValueError("Selector weights must be non-negative and match candidates")
    anchor = tokenize(anchor_text)
    if not anchor:
        raise ValueError("Selector anchor must contain words")
    candidates = [tokenize(text) for text in candidate_texts]
    alignments = [
        _align_to_anchor(anchor, candidate)[0]
        if candidate
        else [None] * len(anchor)
        for candidate in candidates
    ]

    output: list[RoverToken] = []
    for position, current in enumerate(anchor):
        if protect_numeric and any(character.isdigit() for character in current.text):
            output.append(current)
            continue
        scores: dict[str | None, float] = defaultdict(float)
        representatives: dict[str, RoverToken] = {current.normalized: current}
        for aligned, weight in zip(alignments, weights):
            token = aligned[position]
            key = None if token is None else token.normalized
            scores[key] += weight
            if token is not None:
                representatives.setdefault(key, token)
        scores[current.normalized] += current_bias
        scores[None] += null_bias
        best_score = max(scores.values())
        winners = {key for key, score in scores.items() if score == best_score}
        if current.normalized in winners:
            winner = current
        elif None in winners:
            winner = None
        else:
            winner = representatives[sorted(str(key) for key in winners)[0]]
        if winner is not None:
            output.append(winner)
    return output


def anchor_numeric_tokens(
    anchor_text: str,
    numeric_source_text: str,
    *,
    require_non_decreasing_numeric_coverage: bool = True,
) -> list[RoverToken]:
    """Keep anchor text except for edit columns that contain numeric evidence.

    Spoken and written forms such as ``qırx beş`` and ``45`` are aligned in the
    same digit-normalized space used by the Gold evaluator. Numeric insertions
    from the source are retained, anchor-only numeric tokens are removed, and
    non-numeric disagreements stay anchored. Output numbers use compact digit
    form so leading zeroes in phone numbers survive a normalization round-trip.
    """
    anchor = [RoverToken(token, token) for token in evaluation_words(anchor_text)]
    source = [
        RoverToken(token, token) for token in evaluation_words(numeric_source_text)
    ]
    if not anchor:
        raise ValueError("Numeric anchoring requires non-empty anchor text")
    anchor_numeric_count = sum(
        token.normalized.startswith("num:") for token in anchor
    )
    source_numeric_count = sum(
        token.normalized.startswith("num:") for token in source
    )
    if not source or (
        require_non_decreasing_numeric_coverage
        and source_numeric_count < anchor_numeric_count
    ):
        return _render_evaluation_tokens([token.normalized for token in anchor])

    aligned, gaps = _align_to_anchor(anchor, source)
    selected: list[str] = []
    for position, current in enumerate(anchor):
        selected.extend(
            token.normalized
            for token in gaps.get(position, [])
            if token.normalized.startswith("num:")
        )
        candidate = aligned[position]
        current_numeric = current.normalized.startswith("num:")
        candidate_numeric = bool(
            candidate is not None and candidate.normalized.startswith("num:")
        )
        if current_numeric or candidate_numeric:
            if candidate is not None:
                selected.append(candidate.normalized)
        else:
            selected.append(current.normalized)
    selected.extend(
        token.normalized
        for token in gaps.get(len(anchor), [])
        if token.normalized.startswith("num:")
    )
    return _render_evaluation_tokens(selected)


def _render_evaluation_tokens(tokens: Sequence[str]) -> list[RoverToken]:
    output: list[RoverToken] = []
    digits: list[str] = []

    def flush_digits() -> None:
        if not digits:
            return
        text = "".join(digits)
        output.append(RoverToken(text=text, normalized=text))
        digits.clear()

    for token in tokens:
        if token.startswith("num:"):
            digits.append(token.removeprefix("num:"))
            continue
        flush_digits()
        output.append(RoverToken(text=token, normalized=token))
    flush_digits()
    return output


def restore_consensus_clock_tokens(
    tokens: Sequence[RoverToken],
    candidate_texts: Sequence[str],
    *,
    min_support: int = 4,
) -> list[RoverToken]:
    """Restore ``HH:00`` only when several transcripts preserve the clock form."""
    if min_support <= 0:
        raise ValueError("Clock-format support must be positive")
    if min_support > len(candidate_texts):
        return list(tokens)

    output: list[RoverToken] = []
    index = 0
    while index < len(tokens):
        current = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if (
            following is not None
            and current.normalized.isdigit()
            and following.normalized == "00"
            and 0 <= int(current.normalized) <= 23
        ):
            pattern = re.compile(
                rf"(?<!\d){re.escape(current.normalized)}\s*:\s*00(?!\d)"
            )
            support = sum(bool(pattern.search(text)) for text in candidate_texts)
            if support >= min_support:
                output.append(
                    RoverToken(
                        text=f"{current.text}:00",
                        normalized=current.normalized,
                    )
                )
                index += 2
                continue
        output.append(current)
        index += 1
    return output


def fuse_hierarchical(
    texts: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    primary_index: int = 0,
) -> list[RoverToken]:
    """Fuse both anchor words and candidate-only gaps at word level."""
    if len(texts) < 2:
        raise ValueError("ROVER requires at least two transcripts")
    if primary_index < 0 or primary_index >= len(texts):
        raise ValueError("primary_index is out of range")
    resolved_weights = list(weights or [1.0] * len(texts))
    if len(resolved_weights) != len(texts) or any(weight <= 0 for weight in resolved_weights):
        raise ValueError("ROVER weights must be positive and match transcript count")
    candidates = [tokenize(text) for text in texts]
    if any(not candidate for candidate in candidates):
        raise ValueError("Every ROVER transcript must contain words")
    return _fuse_sequences(
        candidates,
        resolved_weights,
        preferred_index=primary_index,
    )
