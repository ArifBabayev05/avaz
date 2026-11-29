from __future__ import annotations

import unittest

from azcall.evaluation import evaluation_words
from azcall.rover import (
    anchor_numeric_tokens,
    align_token_confidences,
    fuse,
    fuse_confidence_weighted,
    fuse_hierarchical,
    restore_consensus_clock_tokens,
    select_aligned_tokens,
    tokenize,
)


class RoverTests(unittest.TestCase):
    def test_restores_clock_format_only_with_strong_consensus(self) -> None:
        restored = restore_consensus_clock_tokens(
            tokenize("Saat 10 00 dan başlayır"),
            [
                "Saat 10:00-dan başlayır",
                "Saat 10:00 dan başlayır",
                "10:00-dan etibarən",
                "Saat 10 : 00 dan başlayır",
                "Saat ondan başlayır",
            ],
            min_support=4,
        )

        self.assertEqual(
            [token.text for token in restored],
            ["Saat", "10:00", "dan", "başlayır"],
        )

    def test_does_not_guess_clock_format_or_merge_phone_prefix(self) -> None:
        weak = restore_consensus_clock_tokens(
            tokenize("Saat 10 00"),
            ["Saat 10:00", "Saat 10 00", "Saat on", "Saat 10"],
            min_support=3,
        )
        phone = restore_consensus_clock_tokens(
            tokenize("055 00"),
            ["055:00"] * 4,
            min_support=4,
        )

        self.assertEqual([token.text for token in weak], ["Saat", "10", "00"])
        self.assertEqual([token.text for token in phone], ["055", "00"])

    def test_majority_selects_substitution(self) -> None:
        tokens = fuse(["salam dünya", "salam dunya", "salam dunya"])
        self.assertEqual([token.text for token in tokens], ["salam", "dunya"])

    def test_majority_suppresses_single_candidate_insertion(self) -> None:
        tokens = fuse(["salam əziz dünya", "salam dünya", "salam dünya"])
        self.assertEqual([token.normalized for token in tokens], ["salam", "dünya"])

    def test_majority_keeps_supported_insertion(self) -> None:
        tokens = fuse(["salam dünya", "salam əziz dünya", "salam əziz dünya"])
        self.assertEqual(
            [token.normalized for token in tokens], ["salam", "əziz", "dünya"]
        )

    def test_weighted_primary_can_break_tie(self) -> None:
        tokens = fuse(["bir iki", "bir üç"], weights=[2.0, 1.0])
        self.assertEqual([token.normalized for token in tokens], ["bir", "iki"])

    def test_confidence_vote_suppresses_uncertain_substitution(self) -> None:
        tokens = fuse_confidence_weighted(
            ["salam iki", "salam üç", "salam üç"],
            [[None, None], [0.99, 0.1], [0.99, 0.1]],
            default_confidence=0.9,
        )

        self.assertEqual([token.normalized for token in tokens], ["salam", "iki"])

    def test_confidence_vote_suppresses_uncertain_shared_insertion(self) -> None:
        tokens = fuse_confidence_weighted(
            ["salam dünya", "salam əziz dünya", "salam əziz dünya"],
            [[None, None], [0.99, 0.1, 0.99], [0.99, 0.1, 0.99]],
            default_confidence=0.9,
        )

        self.assertEqual([token.normalized for token in tokens], ["salam", "dünya"])

    def test_confidence_rows_must_match_tokenized_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "tokenized transcript length"):
            fuse_confidence_weighted(
                ["salam dünya", "salam"],
                [[0.9], [0.9]],
            )

    def test_provider_word_confidences_align_across_missing_word(self) -> None:
        confidences, exact = align_token_confidences(
            "bir iki üç",
            [("bir", 0.9), ("artıq", 0.2), ("iki", 0.8), ("üç", 0.7)],
        )

        self.assertFalse(exact)
        self.assertEqual(confidences, [0.9, 0.8, 0.7])

    def test_aligned_selector_replaces_supported_anchor_token(self) -> None:
        tokens = select_aligned_tokens(
            "salam yanlış dünya",
            ["salam doğru dünya", "salam doğru dünya", "salam yanlış dünya"],
            weights=[1.0, 1.0, 0.5],
            current_bias=0.2,
        )

        self.assertEqual(
            [token.normalized for token in tokens], ["salam", "doğru", "dünya"]
        )

    def test_aligned_selector_never_adds_candidate_gap(self) -> None:
        tokens = select_aligned_tokens(
            "salam dünya",
            ["salam artıq dünya", "salam artıq dünya"],
            weights=[1.0, 1.0],
        )

        self.assertEqual([token.normalized for token in tokens], ["salam", "dünya"])

    def test_aligned_selector_can_protect_numeric_anchor(self) -> None:
        tokens = select_aligned_tokens(
            "nömrə 055",
            ["nömrə 050", "nömrə 050"],
            weights=[1.0, 1.0],
            protect_numeric=True,
        )

        self.assertEqual([token.normalized for token in tokens], ["nömrə", "055"])

    def test_numeric_anchor_uses_source_digits_and_keeps_anchor_words(self) -> None:
        tokens = anchor_numeric_tokens(
            "Kod 055 yanlışdır",
            "Nömrə sıfır beş bir doğrudur",
        )

        self.assertEqual(
            " ".join(token.text for token in tokens),
            "kod 051 yanlışdır",
        )

    def test_numeric_anchor_can_insert_and_remove_numeric_evidence(self) -> None:
        inserted = anchor_numeric_tokens("kod budur", "kod beş budur")
        removed = anchor_numeric_tokens(
            "gözlə bir dəqiqə",
            "gözlə dəqiqə",
            require_non_decreasing_numeric_coverage=False,
        )

        self.assertEqual(" ".join(token.text for token in inserted), "kod 5 budur")
        self.assertEqual(" ".join(token.text for token in removed), "gözlə dəqiqə")

    def test_numeric_anchor_keeps_anchor_when_source_reduces_coverage(self) -> None:
        tokens = anchor_numeric_tokens("nömrə 051 377", "nömrə 051")

        self.assertEqual(" ".join(token.text for token in tokens), "nömrə 051377")

    def test_numeric_anchor_round_trips_leading_zeroes(self) -> None:
        tokens = anchor_numeric_tokens("nömrə 050 770", "nömrə 051 377")
        rendered = " ".join(token.text for token in tokens)

        self.assertEqual(rendered, "nömrə 051377")
        self.assertEqual(
            evaluation_words(rendered),
            evaluation_words("nömrə 051 377"),
        )

    def test_hierarchical_vote_combines_similar_candidate_only_gaps(self) -> None:
        tokens = fuse_hierarchical(
            [
                "salam son",
                "salam bu gun son",
                "salam bu gunler son",
                "salam bu gun son",
            ],
            primary_index=0,
        )

        self.assertEqual(
            [token.normalized for token in tokens],
            ["salam", "bu", "gun", "son"],
        )

    def test_hierarchical_vote_can_suppress_unsupported_gap(self) -> None:
        tokens = fuse_hierarchical(
            ["salam son", "salam artiq son", "salam son", "salam son"],
            primary_index=0,
        )

        self.assertEqual([token.normalized for token in tokens], ["salam", "son"])


if __name__ == "__main__":
    unittest.main()
