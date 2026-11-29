from __future__ import annotations

import unittest

from azcall.consensus_pseudo_labels import consensus_tokens, retained_runs


class ConsensusPseudoLabelTests(unittest.TestCase):
    def test_selects_only_unique_vote_winners(self) -> None:
        selected, _anchor = consensus_tokens(
            [
                "salam mən gəldim indi",
                "salam mən getdim indi",
                "salam mən gəldim indi",
                "salam sən getdim indi",
            ],
            min_votes=3,
        )

        self.assertEqual(
            [None if item is None else item.token.normalized for item in selected],
            ["salam", "mən", None, "indi"],
        )

    def test_retains_only_long_enough_contiguous_runs(self) -> None:
        selected, _anchor = consensus_tokens(
            ["a b c d e", "a b x d e", "a b y d e"], min_votes=3
        )

        retained = retained_runs(selected, min_run_words=2)

        self.assertEqual([item.token.normalized for item in retained], ["a", "b", "d", "e"])

    def test_rejects_invalid_vote_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_votes"):
            consensus_tokens(["a", "a"], min_votes=1)


if __name__ == "__main__":
    unittest.main()
