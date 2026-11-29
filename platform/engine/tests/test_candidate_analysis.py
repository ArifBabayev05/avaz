from __future__ import annotations

import unittest

import numpy as np

from azcall.rover import RoverToken
from scripts.analyze_family_vote_selector import _select_key
from scripts.analyze_guarded_gap_recovery import _best_gap
from scripts.train_candidate_selector import (
    Choice,
    Slot,
    WordBigramModel,
    _error_count,
    _fit,
    _select,
)


class CandidateAnalysisTests(unittest.TestCase):
    def test_correlated_gemini_votes_count_as_one_family(self) -> None:
        votes = {
            "anchor": [("scribe", "elevenlabs"), ("chirp", "google-stt")],
            "other": [
                ("g37", "gemini"),
                ("g35", "gemini"),
                ("g31", "gemini"),
                ("soniox", "soniox"),
            ],
        }

        selected = _select_key(
            "anchor",
            votes,
            minimum_provider_support=3,
            minimum_family_support=2,
            minimum_provider_margin=1,
            minimum_family_margin=1,
        )

        self.assertEqual(selected, "anchor")

    def test_independent_family_margin_can_replace_anchor(self) -> None:
        votes = {
            "anchor": [("chirp", "google-stt")],
            "other": [
                ("g37", "gemini"),
                ("soniox", "soniox"),
                ("scribe", "elevenlabs"),
            ],
        }

        selected = _select_key(
            "anchor",
            votes,
            minimum_provider_support=3,
            minimum_family_support=3,
            minimum_provider_margin=1,
            minimum_family_margin=1,
        )

        self.assertEqual(selected, "other")

    def test_numeric_anchor_cannot_be_deleted(self) -> None:
        votes = {
            "num:5": [("chirp", "google-stt")],
            None: [
                ("g37", "gemini"),
                ("soniox", "soniox"),
                ("scribe", "elevenlabs"),
            ],
        }

        selected = _select_key(
            "num:5",
            votes,
            minimum_provider_support=3,
            minimum_family_support=3,
            minimum_provider_margin=1,
            minimum_family_margin=1,
        )

        self.assertEqual(selected, "num:5")

    def test_gap_recovery_requires_independent_families(self) -> None:
        gap = [RoverToken("salam", "salam")]
        candidates = [
            ("g37", "gemini", {1: gap}),
            ("g35", "gemini", {1: gap}),
            ("soniox", "soniox", {1: gap}),
        ]

        accepted = _best_gap(
            candidates,
            1,
            minimum_provider_support=3,
            minimum_family_support=2,
            minimum_numeric_family_support=3,
        )
        rejected = _best_gap(
            candidates,
            1,
            minimum_provider_support=3,
            minimum_family_support=3,
            minimum_numeric_family_support=3,
        )

        self.assertEqual(accepted, gap)
        self.assertEqual(rejected, [])

    def test_learned_selector_cannot_delete_anchor_token(self) -> None:
        current = Choice(
            key=("salam",),
            tokens=[RoverToken("salam", "salam")],
            features=np.array([0.0, 0.0]),
            support_count=1,
        )
        deletion = Choice(
            key=(),
            tokens=[],
            features=np.array([0.0, 10.0]),
            support_count=5,
        )
        slot = Slot(
            choices=[current, deletion],
            target_index=1,
            current_index=0,
            left_context="",
            right_context="",
            is_token=True,
        )

        selected = _select(
            slot,
            np.array([0.0, 1.0]),
            min_margin=0.0,
            min_support=1,
            language_model=WordBigramModel.train([["salam"]]),
            language_weight=0.0,
        )

        self.assertEqual(selected, current.tokens)

    def test_learned_selector_does_not_train_on_gap_slots(self) -> None:
        gap = Slot(
            choices=[
                Choice(
                    key=(),
                    tokens=[],
                    features=np.zeros(5),
                    support_count=1,
                )
            ],
            target_index=0,
            current_index=0,
            left_context="",
            right_context="",
            is_token=False,
        )

        with self.assertRaisesRegex(ValueError, "No trainable selector slots"):
            _fit([gap], l2=0.1, epochs=1)

    def test_selector_scoring_does_not_normalize_numeric_tokens_twice(self) -> None:
        self.assertEqual(_error_count(["num:5"], ["num:5"]), 0)


if __name__ == "__main__":
    unittest.main()
