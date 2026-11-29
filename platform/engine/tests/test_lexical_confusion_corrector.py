from __future__ import annotations

import unittest

from azcall.lexical_confusion_corrector import apply_lexical_rules, train_lexical_rules


class LexicalConfusionCorrectorTests(unittest.TestCase):
    def test_requires_repeated_cross_group_evidence_and_counts_correct_usage(self) -> None:
        rules = train_lexical_rules(
            [
                ("g1", "kontakt kredit", "kontak kiredit"),
                ("g2", "kontakt kredit", "kontak kiredit"),
                ("g3", "kontakt kredit", "kontakt kredit"),
            ],
            min_precision=0.6,
        )

        self.assertEqual(
            {(row["source"], row["target"]) for row in rules["rules"]},
            {("kontak", "kontakt"), ("kiredit", "kredit")},
        )

    def test_does_not_replace_a_word_that_is_usually_correct(self) -> None:
        rules = train_lexical_rules(
            [
                ("g1", "kart", "kart"),
                ("g2", "kart", "kart"),
                ("g3", "kontakt", "kart"),
            ],
            min_count=1,
            min_source_groups=1,
            min_precision=0.75,
        )

        self.assertEqual(rules["rules"], [])

    def test_applies_rules_to_segments_words_and_preserves_roles(self) -> None:
        source = "a" * 16
        result = {
            "source_id": source,
            "model": "test",
            "transcript": {
                "text": "Kontak kiredit",
                "segments": [
                    {
                        "role": "operator",
                        "text": "Kontak kiredit",
                        "words": [{"text": "Kontak"}, {"text": "kiredit"}],
                    }
                ],
            },
        }
        rules = {
            "method": "test",
            "rules": [
                {"source": "kontak", "target": "kontakt"},
                {"source": "kiredit", "target": "kredit"},
            ],
        }

        corrected = apply_lexical_rules(result, rules)

        self.assertEqual(corrected["transcript"]["text"], "Kontakt kredit")
        self.assertEqual(corrected["transcript"]["segments"][0]["role"], "operator")
        self.assertEqual(
            [word["text"] for word in corrected["transcript"]["segments"][0]["words"]],
            ["Kontakt", "kredit"],
        )


if __name__ == "__main__":
    unittest.main()
