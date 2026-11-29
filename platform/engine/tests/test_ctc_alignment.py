from __future__ import annotations

import unittest

import torch

from azcall.ctc_alignment import forced_align_log_probs


class CtcForcedAlignmentTests(unittest.TestCase):
    def test_aligns_two_distinct_targets_through_blanks(self) -> None:
        probabilities = torch.tensor(
            [
                [0.90, 0.05, 0.05],
                [0.05, 0.90, 0.05],
                [0.90, 0.05, 0.05],
                [0.05, 0.05, 0.90],
                [0.90, 0.05, 0.05],
            ]
        )
        alignment, scores = forced_align_log_probs(
            probabilities.log().unsqueeze(0),
            torch.tensor([[1, 2]]),
            blank=0,
        )

        self.assertEqual(alignment.tolist(), [[0, 1, 0, 2, 0]])
        self.assertEqual(scores.shape, alignment.shape)

    def test_requires_blank_between_repeated_targets(self) -> None:
        probabilities = torch.tensor(
            [
                [0.05, 0.90],
                [0.90, 0.05],
                [0.05, 0.90],
            ]
        )
        alignment, _scores = forced_align_log_probs(
            probabilities.log().unsqueeze(0),
            torch.tensor([[1, 1]]),
            blank=0,
        )

        self.assertEqual(alignment.tolist(), [[1, 0, 1]])

    def test_rejects_impossible_repeated_target_alignment(self) -> None:
        with self.assertRaisesRegex(ValueError, "No valid CTC alignment"):
            forced_align_log_probs(
                torch.zeros((1, 2, 2)),
                torch.tensor([[1, 1]]),
                blank=0,
            )


if __name__ == "__main__":
    unittest.main()
