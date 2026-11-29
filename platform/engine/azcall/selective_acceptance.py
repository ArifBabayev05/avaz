from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from .evaluation import evaluation_words
from .rover import RoverToken, _align_to_anchor
from .transcript_adjudicator import result_text


SELECTIVE_ACCEPTANCE_STRATEGY_VERSION = (
    "six-family-unanimous-soniox-confidence-shadow-v2"
)


@dataclass(frozen=True, slots=True)
class SelectiveAcceptanceConfig:
    expected_candidate_count: int = 6
    minimum_support: int = 6
    minimum_timing_confidence: float = 0.6

    def __post_init__(self) -> None:
        if self.expected_candidate_count <= 0:
            raise ValueError("expected_candidate_count must be positive")
        if not 1 <= self.minimum_support <= self.expected_candidate_count:
            raise ValueError(
                "minimum_support must be between one and expected_candidate_count"
            )
        if not 0.0 <= self.minimum_timing_confidence <= 1.0:
            raise ValueError(
                "minimum_timing_confidence must be between zero and one"
            )


def _evaluation_tokens(text: str) -> list[RoverToken]:
    return [RoverToken(word, word) for word in evaluation_words(text)]


def _timing_confidences(
    anchor: Sequence[RoverToken], timing_result: dict
) -> list[float | None]:
    timing_tokens: list[RoverToken] = []
    confidences: list[float | None] = []
    for segment in timing_result.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            raw_probability = word.get("probability")
            probability = (
                float(raw_probability) if raw_probability is not None else None
            )
            if probability is not None and not 0.0 <= probability <= 1.0:
                raise ValueError("Timing word probability must be between zero and one")
            for token in evaluation_words(str(word.get("text", ""))):
                timing_tokens.append(RoverToken(str(len(confidences)), token))
                confidences.append(probability)
    if not timing_tokens:
        return [None] * len(anchor)
    aligned, _gaps = _align_to_anchor(anchor, timing_tokens)
    return [
        None if token is None else confidences[int(token.text)]
        for token in aligned
    ]


def build_selective_acceptance_shadow(
    *,
    anchor_result: dict,
    candidate_results: Sequence[dict],
    timing_result: dict,
    config: SelectiveAcceptanceConfig | None = None,
) -> dict:
    """Mark only strongly supported evaluation tokens as high-confidence shadow data.

    This output is deliberately non-promotable.  It records confidence evidence for
    later validation and UI review without deleting, replacing, or certifying any
    transcript words.
    """

    selected_config = config or SelectiveAcceptanceConfig()
    if len(candidate_results) != selected_config.expected_candidate_count:
        raise ValueError(
            "Candidate count does not match the selective-acceptance configuration"
        )

    anchor = _evaluation_tokens(result_text(anchor_result))
    aligned_candidates = []
    for result in candidate_results:
        aligned, _gaps = _align_to_anchor(
            anchor, _evaluation_tokens(result_text(result))
        )
        aligned_candidates.append(aligned)
    timing_confidences = _timing_confidences(anchor, timing_result)

    words = []
    for index, token in enumerate(anchor):
        support = sum(
            aligned[index] is not None
            and aligned[index].normalized == token.normalized
            for aligned in aligned_candidates
        )
        timing_confidence = timing_confidences[index]
        accepted = bool(
            support >= selected_config.minimum_support
            and timing_confidence is not None
            and timing_confidence >= selected_config.minimum_timing_confidence
        )
        words.append(
            {
                "index": index,
                "evaluation_token": token.normalized,
                "support": support,
                "candidate_count": len(candidate_results),
                "timing_confidence": (
                    round(timing_confidence, 6)
                    if timing_confidence is not None
                    else None
                ),
                "high_confidence_shadow": accepted,
            }
        )

    accepted_count = sum(word["high_confidence_shadow"] for word in words)
    return {
        "strategy": SELECTIVE_ACCEPTANCE_STRATEGY_VERSION,
        "status": "shadow_only_not_a_human_gold_accuracy_claim",
        "selected_for_production": False,
        "configuration": asdict(selected_config),
        "word_count": len(words),
        "high_confidence_word_count": accepted_count,
        "high_confidence_word_ratio": round(
            accepted_count / max(1, len(words)), 6
        ),
        "words": words,
    }
