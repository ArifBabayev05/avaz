from __future__ import annotations

import unittest

import numpy as np

from azcall.models import DiarizationResult, SpeakerTurn
from azcall.voice_roles import (
    VoiceRoleThresholds,
    clean_speaker_intervals,
    interval_duration,
    match_expected_operator,
    split_intervals,
    voice_match_confidence,
)


class VoiceRoleTests(unittest.TestCase):
    def test_thresholds_reject_unsafe_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "similarity"):
            VoiceRoleThresholds(min_similarity=1.1)
        with self.assertRaisesRegex(ValueError, "duration"):
            VoiceRoleThresholds(min_query_sec=0.0)

    def test_clean_intervals_exclude_padded_overlap(self) -> None:
        diarization = DiarizationResult(
            16000,
            [SpeakerTurn(0.0, 5.0, 0), SpeakerTurn(1.0, 2.0, 1)],
            {0: 5.0, 1: 1.0},
            [(1.0, 2.0), (3.0, 3.5)],
            1.5,
        )
        intervals = clean_speaker_intervals(diarization, 0)
        expected = [(0.0, 0.9), (2.1, 2.9), (3.6, 5.0)]
        self.assertEqual(len(intervals), len(expected))
        for actual, wanted in zip(intervals, expected, strict=True):
            self.assertAlmostEqual(actual[0], wanted[0])
            self.assertAlmostEqual(actual[1], wanted[1])

    def test_split_intervals_has_disjoint_balanced_audio(self) -> None:
        left, right = split_intervals([(0.0, 2.0), (4.0, 8.0)])
        self.assertAlmostEqual(interval_duration(left), 3.0)
        self.assertAlmostEqual(interval_duration(right), 3.0)
        self.assertEqual(left[-1], (4.0, 5.0))
        self.assertEqual(right[0], (5.0, 8.0))

    def test_short_split_fails_closed(self) -> None:
        self.assertEqual(split_intervals([(0.0, 2.0)]), ([], []))

    def test_split_tolerates_floating_point_boundary(self) -> None:
        left, right = split_intervals(
            [(0.0, 0.9999999999998), (2.0, 3.0000000000001)],
            min_side_sec=1.0,
        )
        self.assertTrue(left)
        self.assertTrue(right)

    def test_operator_match_accepts_clear_voiceprint(self) -> None:
        result = match_expected_operator(
            np.array([1.0, 0.0, 0.0]),
            {
                0: np.array([0.98, 0.1, 0.0]),
                1: np.array([0.1, 0.98, 0.0]),
            },
            {0: 8.0, 1: 8.0},
        )
        self.assertEqual(result.decision, "accepted")
        self.assertEqual(result.selected_speaker, 0)
        self.assertGreater(result.margin, 0.8)
        self.assertFalse(result.to_dict()["contains_embedding"])
        self.assertGreaterEqual(voice_match_confidence(result), 0.75)

    def test_operator_match_rejects_small_margin(self) -> None:
        result = match_expected_operator(
            np.array([1.0, 0.0]),
            {0: np.array([0.8, 0.6]), 1: np.array([0.79, 0.61])},
            {0: 8.0, 1: 8.0},
            VoiceRoleThresholds(
                min_similarity=0.5,
                min_margin=0.08,
                min_query_sec=1.5,
                min_enrollment_sec=1.5,
            ),
        )
        self.assertEqual(result.decision, "review_required")
        self.assertIn("LOW_VOICE_MARGIN", result.reasons)
        self.assertEqual(voice_match_confidence(result), 0.0)

    def test_operator_match_requires_two_speakers(self) -> None:
        result = match_expected_operator(
            np.array([1.0, 0.0]), {0: np.array([1.0, 0.0])}, {0: 2.0}
        )
        self.assertEqual(result.selected_speaker, None)
        self.assertIn("INSUFFICIENT_CANDIDATE_SPEAKERS", result.reasons)


if __name__ == "__main__":
    unittest.main()
