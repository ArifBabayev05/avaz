from __future__ import annotations

import unittest

from azcall.family_medoid import FamilyMedoidCandidate, select_family_medoid


class FamilyMedoidTests(unittest.TestCase):
    def test_correlated_variants_count_as_one_family(self) -> None:
        candidates = [
            FamilyMedoidCandidate("production", "production", "salam sizə"),
            FamilyMedoidCandidate("gemini-a", "gemini", "xalam sizə"),
            FamilyMedoidCandidate("gemini-b", "gemini", "xalam sizə"),
            FamilyMedoidCandidate("soniox", "soniox", "salam sizə"),
            FamilyMedoidCandidate("scribe", "scribe", "salam bizə"),
        ]

        selected, scores = select_family_medoid(candidates)

        self.assertEqual(selected.name, "production")
        self.assertLess(scores["production"], scores["gemini-a"])

    def test_candidate_order_breaks_exact_ties(self) -> None:
        candidates = [
            FamilyMedoidCandidate("anchor", "anchor", "salam"),
            FamilyMedoidCandidate("other", "other", "salam"),
        ]

        selected, _scores = select_family_medoid(candidates)

        self.assertEqual(selected.name, "anchor")

    def test_rejects_empty_transcript(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            select_family_medoid(
                [
                    FamilyMedoidCandidate("anchor", "anchor", "salam"),
                    FamilyMedoidCandidate("empty", "other", ""),
                ]
            )


if __name__ == "__main__":
    unittest.main()
