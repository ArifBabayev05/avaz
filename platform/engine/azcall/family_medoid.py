from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .evaluation import edit_counts, evaluation_words


@dataclass(frozen=True, slots=True)
class FamilyMedoidCandidate:
    name: str
    family: str
    text: str


def _normalized_distance(left: str, right: str) -> float:
    left_words = evaluation_words(left)
    right_words = evaluation_words(right)
    edits = edit_counts(left_words, right_words)
    errors = edits.substitutions + edits.deletions + edits.insertions
    return errors / max(len(left_words), len(right_words), 1)


def select_family_medoid(
    candidates: Sequence[FamilyMedoidCandidate],
) -> tuple[FamilyMedoidCandidate, dict[str, float]]:
    """Select the transcript closest to every independent provider family.

    Multiple variants from one model family contribute only their minimum
    distance, preventing correlated variants from outvoting independent models.
    Candidate order is the deterministic tie-breaker.
    """
    if len(candidates) < 2:
        raise ValueError("Family medoid selection requires at least two candidates")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError("Candidate names must be unique and non-empty")
    if any(not candidate.family.strip() for candidate in candidates):
        raise ValueError("Candidate families must be non-empty")
    if any(not candidate.text.strip() for candidate in candidates):
        raise ValueError("Candidate transcripts must be non-empty")

    families = list(dict.fromkeys(candidate.family for candidate in candidates))
    scores: dict[str, float] = {}
    for candidate in candidates:
        score = 0.0
        for family in families:
            if family == candidate.family:
                continue
            family_distances = [
                _normalized_distance(candidate.text, other.text)
                for other in candidates
                if other.family == family
            ]
            score += min(family_distances)
        scores[candidate.name] = round(score, 8)
    selected = min(
        candidates,
        key=lambda candidate: (scores[candidate.name], names.index(candidate.name)),
    )
    return selected, scores
