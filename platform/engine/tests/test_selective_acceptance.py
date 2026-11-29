from __future__ import annotations

import pytest

from azcall.selective_acceptance import (
    SelectiveAcceptanceConfig,
    build_selective_acceptance_shadow,
)


def _result(text: str, probabilities: list[float] | None = None) -> dict:
    words = text.split()
    return {
        "transcript": {
            "text": text,
            "segments": [
                {
                    "words": [
                        {
                            "text": word,
                            "probability": (
                                probabilities[index]
                                if probabilities is not None
                                else None
                            ),
                        }
                        for index, word in enumerate(words)
                    ]
                }
            ],
        }
    }


def test_selective_acceptance_requires_unanimity_and_timing_confidence() -> None:
    anchor = _result("salam dünya")
    candidates = [_result("salam dünya") for _index in range(6)]
    candidates[-1] = _result("salam dunya")

    shadow = build_selective_acceptance_shadow(
        anchor_result=anchor,
        candidate_results=candidates,
        timing_result=_result("salam dünya", [0.95, 0.85]),
    )

    assert shadow["selected_for_production"] is False
    assert shadow["high_confidence_word_count"] == 1
    assert shadow["words"][0]["high_confidence_shadow"] is True
    assert shadow["words"][1]["high_confidence_shadow"] is False


def test_selective_acceptance_uses_numeric_equivalence() -> None:
    shadow = build_selective_acceptance_shadow(
        anchor_result=_result("on iki"),
        candidate_results=[_result("12") for _index in range(6)],
        timing_result=_result("12", [0.97]),
    )

    assert [word["evaluation_token"] for word in shadow["words"]] == [
        "num:1",
        "num:2",
    ]
    assert shadow["high_confidence_word_count"] == 2


def test_selective_acceptance_fails_closed_without_timing_confidence() -> None:
    shadow = build_selective_acceptance_shadow(
        anchor_result=_result("salam"),
        candidate_results=[_result("salam") for _index in range(6)],
        timing_result=_result("salam"),
    )

    assert shadow["high_confidence_word_count"] == 0


def test_selective_acceptance_rejects_wrong_candidate_count() -> None:
    with pytest.raises(ValueError, match="Candidate count"):
        build_selective_acceptance_shadow(
            anchor_result=_result("salam"),
            candidate_results=[_result("salam") for _index in range(5)],
            timing_result=_result("salam", [0.99]),
        )


def test_selective_acceptance_validates_configuration() -> None:
    with pytest.raises(ValueError, match="minimum_support"):
        SelectiveAcceptanceConfig(expected_candidate_count=6, minimum_support=7)
