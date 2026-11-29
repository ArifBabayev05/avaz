from __future__ import annotations

import unittest

import numpy as np

from azcall.rover import RoverToken
from scripts.train_candidate_selector import (
    Call,
    WordBigramModel,
    _fit,
    _apply_selected_words_to_anchor,
    _predict,
    _select,
    _slot,
    _surface_words,
)


def _token(text: str) -> RoverToken:
    return RoverToken(text, text)


class CandidateSelectorDeletionTests(unittest.TestCase):
    def test_internal_numeric_tokens_render_as_plain_transcript_text(self) -> None:
        self.assertEqual(
            _surface_words(["zəng", "num:051", "num:20", "manat"]),
            ["zəng", "051", "20", "manat"],
        )

    def test_empty_alternative_is_opt_in(self) -> None:
        current = _token("artıq")
        slot = _slot(
            variants=[[], [current]],
            target=[],
            current=[current],
            model_count=2,
            is_token=True,
            left_context="sol",
            right_context="sağ",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[-4] = 10.0
        language_model = WordBigramModel.train([["sol", "sağ"]])

        kept = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=language_model,
            language_weight=0.0,
            allow_deletions=False,
        )
        deleted = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=language_model,
            language_weight=0.0,
            allow_deletions=True,
        )

        self.assertEqual([token.text for token in kept], ["artıq"])
        self.assertEqual(deleted, [])

    def test_numeric_anchor_token_is_never_deleted(self) -> None:
        current = _token("20")
        slot = _slot(
            variants=[[], [current]],
            target=[],
            current=[current],
            model_count=2,
            is_token=True,
            left_context="",
            right_context="manat",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[-4] = 10.0

        selected = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=WordBigramModel.train([["20", "manat"]]),
            language_weight=0.0,
            allow_deletions=True,
        )

        self.assertEqual([token.text for token in selected], ["20"])

    def test_short_anchor_token_can_be_protected_from_deletion(self) -> None:
        current = _token("x")
        slot = _slot(
            variants=[[], [current]],
            target=[],
            current=[current],
            model_count=2,
            is_token=True,
            left_context="honor",
            right_context="9",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[-4] = 10.0

        selected = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=WordBigramModel.train([["honor", "x", "9"]]),
            language_weight=0.0,
            allow_deletions=True,
            minimum_deletion_token_length=2,
        )

        self.assertEqual([token.text for token in selected], ["x"])

    def test_substitution_can_require_stronger_support(self) -> None:
        current = _token("olmayıb")
        alternative = _token("olmur")
        slot = _slot(
            variants=[[alternative], [alternative], [current]],
            target=[],
            current=[current],
            model_count=3,
            is_token=True,
            left_context="daxil",
            right_context="ki",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[0] = 2.0
        weights[1] = 2.0
        language_model = WordBigramModel.train([["daxil", "olmur", "ki"]])

        selected = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=language_model,
            language_weight=0.0,
            minimum_substitution_support=3,
        )

        self.assertEqual([token.text for token in selected], ["olmayıb"])

    def test_pairwise_support_feature_marks_candidate_agreement(self) -> None:
        current = _token("olmayıb")
        alternative = _token("olmur")
        slot = _slot(
            variants=[[alternative], [current], [alternative]],
            target=[],
            current=[current],
            model_count=3,
            is_token=True,
            left_context="daxil",
            right_context="ki",
            pairwise_support_features=True,
        )
        alternative_choice = next(
            choice for choice in slot.choices if choice.key == ("olmur",)
        )

        self.assertEqual(len(alternative_choice.features), 11)
        self.assertEqual(alternative_choice.features[3], 0.0)
        self.assertEqual(alternative_choice.features[4], 1.0)
        self.assertEqual(alternative_choice.features[5], 0.0)

    def test_near_duplicate_substitution_can_keep_anchor_spelling(self) -> None:
        current = _token("burdakı")
        alternative = _token("buradakı")
        slot = _slot(
            variants=[[alternative], [alternative], [current]],
            target=[],
            current=[current],
            model_count=3,
            is_token=True,
            left_context="",
            right_context="usta",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[0] = 2.0
        weights[1] = 2.0
        language_model = WordBigramModel.train([["buradakı", "usta"]])

        selected = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=2,
            language_model=language_model,
            language_weight=0.0,
            minimum_substitution_character_distance=2,
        )

        self.assertEqual([token.text for token in selected], ["burdakı"])

    def test_deletion_can_require_stronger_support(self) -> None:
        current = _token("ata")
        slot = _slot(
            variants=[[], [], [current]],
            target=[],
            current=[current],
            model_count=3,
            is_token=True,
            left_context="soyad",
            right_context="adı",
        )
        weights = np.zeros(len(slot.choices[0].features), dtype=np.float64)
        weights[-4] = 10.0

        selected = _select(
            slot,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=WordBigramModel.train([["soyad", "ata", "adı"]]),
            language_weight=0.0,
            allow_deletions=True,
            minimum_deletion_support=3,
        )

        self.assertEqual([token.text for token in selected], ["ata"])

    def test_deletion_labels_are_trainable_only_when_enabled(self) -> None:
        slots = []
        for word in ("artıq", "səhv", "əlavə"):
            current = _token(word)
            slots.append(
                _slot(
                    variants=[[], [current]],
                    target=[],
                    current=[current],
                    model_count=2,
                    is_token=True,
                    left_context="sol",
                    right_context="sağ",
                )
            )

        with self.assertRaisesRegex(ValueError, "No trainable"):
            _fit(slots, l2=0.1, allow_deletions=False, epochs=2)
        weights = _fit(slots, l2=0.1, allow_deletions=True, epochs=10)

        self.assertGreater(weights[-4], weights[-5])

    def test_terminal_multi_token_deletion_can_be_restored(self) -> None:
        anchor_result = {
            "transcript": {
                "text": "oldu sağ olun",
                "segments": [],
            }
        }
        current_slots = []
        for word in ("oldu", "sağ", "olun"):
            token = _token(word)
            current_slots.append(
                _slot(
                    variants=[[token], []],
                    target=[],
                    current=[token],
                    model_count=2,
                    is_token=True,
                    left_context="",
                    right_context="",
                )
            )
        call = Call(
            call_id="call_01",
            group="source",
            reference=[],
            anchor_result=anchor_result,
            slots=current_slots,
        )
        weights = np.zeros(len(current_slots[0].choices[0].features), dtype=np.float64)
        weights[1] = 10.0
        language_model = WordBigramModel.train([["oldu"]])

        unguarded = _predict(
            call,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=language_model,
            language_weight=0.0,
            allow_deletions=True,
        )
        guarded = _predict(
            call,
            weights,
            min_margin=0.0,
            min_support=1,
            language_model=language_model,
            language_weight=0.0,
            allow_deletions=True,
            protect_terminal_deletion_run=2,
        )

        self.assertEqual(unguarded, [])
        self.assertEqual(guarded, ["oldu", "sağ", "olun"])

    def test_safe_anchor_edit_preserves_roles_timing_and_numeric_surface(self) -> None:
        anchor = {
            "source_id": "a" * 16,
            "diarization": {"strategy": "kept"},
            "transcript": {
                "text": "ünvan deyil 26",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "role": "customer",
                        "speaker": "speaker_1",
                        "text": "ünvan deyil 26",
                        "words": [
                            {"text": "ünvan", "normalized": "ünvan", "start": 0.0, "end": 0.2, "role": "customer", "speaker": "speaker_1"},
                            {"text": "deyil", "normalized": "deyil", "start": 0.2, "end": 0.4, "role": "customer", "speaker": "speaker_1"},
                            {"text": "26", "normalized": "26", "start": 0.4, "end": 0.6, "role": "customer", "speaker": "speaker_1"},
                        ],
                    }
                ],
            },
        }

        rendered, applied = _apply_selected_words_to_anchor(
            anchor, ["ünvan", "yadımdadır", "num:2", "num:6"]
        )

        self.assertTrue(applied)
        self.assertEqual(rendered["transcript"]["text"], "ünvan yadımdadır 26")
        self.assertEqual(rendered["diarization"], {"strategy": "kept"})
        self.assertEqual(
            rendered["transcript"]["segments"][0]["words"][1]["role"],
            "customer",
        )


if __name__ == "__main__":
    unittest.main()
