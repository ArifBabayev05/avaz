from __future__ import annotations

import unittest

from scripts.prepare_whisper_checkpoint import normalize_tokenizer_config


class CheckpointPreparationTests(unittest.TestCase):
    def test_normalizes_transformers_five_special_token_list(self) -> None:
        result = normalize_tokenizer_config(
            {"extra_special_tokens": ["<|az|>", "<|transcribe|>"]}
        )
        self.assertEqual(
            result["additional_special_tokens"],
            ["<|az|>", "<|transcribe|>"],
        )
        self.assertNotIn("extra_special_tokens", result)

    def test_preserves_already_normalized_metadata(self) -> None:
        original = {
            "extra_special_tokens": {
                "additional_special_tokens": ["<|az|>"]
            }
        }
        self.assertEqual(normalize_tokenizer_config(original), original)


if __name__ == "__main__":
    unittest.main()
