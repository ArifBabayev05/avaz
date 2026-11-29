from __future__ import annotations

from copy import deepcopy

from .evaluation import evaluation_words, numeric_entities
from .transcript_adjudicator import result_text


def numeric_sequence(result: dict) -> list[str]:
    """Return normalized numeric entities in transcript order."""
    return numeric_entities(evaluation_words(result_text(result)))


def route_numeric_disagreement(
    *,
    baseline: dict,
    audio_judge: dict,
) -> tuple[dict, dict]:
    """Use the audio judge only when its numeric sequence differs from baseline."""
    baseline_source = str(baseline.get("source_id") or "")
    judge_source = str(audio_judge.get("source_id") or "")
    if not baseline_source or baseline_source != judge_source:
        raise ValueError("Numeric router candidate source_id mismatch")

    baseline_numbers = numeric_sequence(baseline)
    judge_numbers = numeric_sequence(audio_judge)
    use_audio_judge = baseline_numbers != judge_numbers
    selected = audio_judge if use_audio_judge else baseline
    result = deepcopy(selected)
    decision = {
        "selected": "audio_judge" if use_audio_judge else "baseline",
        "reason": (
            "numeric_sequence_disagreement"
            if use_audio_judge
            else "numeric_sequence_agreement"
        ),
        "baseline_numeric_entities": baseline_numbers,
        "audio_judge_numeric_entities": judge_numbers,
        "gold_used": False,
        "promotion_allowed": False,
    }
    result["benchmark_type"] = "gold_free_numeric_disagreement_router"
    result["provider"] = "local_numeric_disagreement_router"
    result["model"] = "local/numeric-disagreement-router-v1"
    result["model_family"] = "local-routing"
    result["numeric_disagreement_router"] = decision
    return result, decision
