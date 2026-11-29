from __future__ import annotations

import unittest

import numpy as np

from azcall.elevenlabs_tts_training import mix_dialogue, validate_authored_dialogues


class ElevenLabsTtsTrainingTests(unittest.TestCase):
    def test_authored_dialogues_require_source_isolated_splits(self) -> None:
        dialogues = validate_authored_dialogues(
            {
                "schema_version": 1,
                "dialogues": [
                    {
                        "dialogue_id": "train-one",
                        "split": "train",
                        "turns": [
                            {"role": "operator", "text": "Salam, buyurun."},
                            {"role": "customer", "text": "Məlumat almaq istəyirəm."},
                        ],
                    },
                    {
                        "dialogue_id": "validation-one",
                        "split": "validation",
                        "turns": [
                            {"role": "operator", "text": "Salam, eşidirəm sizi."},
                            {"role": "customer", "text": "Çatdırılma nə vaxtdır?"},
                        ],
                    },
                ],
            }
        )
        self.assertEqual([row["split"] for row in dialogues], ["train", "validation"])

    def test_dialogue_mix_is_deterministic_and_preserves_turn_order(self) -> None:
        turns = [
            {
                "role": "operator",
                "text": "Salam",
                "voice_id": "operator",
                "samples": np.full(16000, 1000, dtype=np.float32),
            },
            {
                "role": "customer",
                "text": "Buyurun",
                "voice_id": "customer",
                "samples": np.full(8000, 500, dtype=np.float32),
            },
        ]
        first, first_timeline = mix_dialogue(turns)
        second, second_timeline = mix_dialogue(turns)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first_timeline, second_timeline)
        self.assertEqual([row["text"] for row in first_timeline], ["Salam", "Buyurun"])
        self.assertGreater(first.size, 16000)


if __name__ == "__main__":
    unittest.main()
