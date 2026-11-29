from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .rover import RoverToken, _align_to_anchor, tokenize


@dataclass(frozen=True)
class ConsensusToken:
    anchor_index: int
    token: RoverToken
    votes: int


def consensus_tokens(
    texts: Sequence[str],
    *,
    min_votes: int,
    anchor_index: int = 0,
) -> tuple[list[ConsensusToken | None], list[RoverToken]]:
    """Return unique, non-empty token votes aligned to a chosen transcript.

    Each input must represent a distinct model family.  The function deliberately
    does not count an adjudicator derived from those same inputs as an extra vote.
    """
    if len(texts) < 2:
        raise ValueError("Consensus requires at least two transcripts")
    if not 2 <= min_votes <= len(texts):
        raise ValueError("min_votes must be between two and the transcript count")
    if not 0 <= anchor_index < len(texts):
        raise ValueError("anchor_index is out of range")
    sequences = [tokenize(text) for text in texts]
    if any(not sequence for sequence in sequences):
        raise ValueError("Consensus transcripts must contain words")
    anchor = sequences[anchor_index]
    aligned = [_align_to_anchor(anchor, sequence)[0] for sequence in sequences]
    selected: list[ConsensusToken | None] = []
    for position in range(len(anchor)):
        counts = Counter(
            token.normalized
            for row in aligned
            if (token := row[position]) is not None
        )
        if not counts:
            selected.append(None)
            continue
        best_count = max(counts.values())
        winners = [key for key, count in counts.items() if count == best_count]
        if best_count < min_votes or len(winners) != 1:
            selected.append(None)
            continue
        winner = winners[0]
        representative = next(
            token
            for row in aligned
            if (token := row[position]) is not None
            and token.normalized == winner
        )
        selected.append(
            ConsensusToken(
                anchor_index=position,
                token=representative,
                votes=best_count,
            )
        )
    return selected, anchor


def retained_runs(
    selected: Sequence[ConsensusToken | None], *, min_run_words: int
) -> list[ConsensusToken]:
    if min_run_words < 1:
        raise ValueError("min_run_words must be positive")
    retained: list[ConsensusToken] = []
    run: list[ConsensusToken] = []
    for token in [*selected, None]:
        if token is not None:
            run.append(token)
            continue
        if len(run) >= min_run_words:
            retained.extend(run)
        run = []
    return retained

