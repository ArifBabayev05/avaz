from __future__ import annotations

import unittest

from azcall.model_prepare import (
    OPTIONAL_MODEL_FILES,
    REQUIRED_MODEL_FILES,
    faster_whisper_preprocessor_config,
    normalized_tokenizer_config,
)


class ModelPrepareTests(unittest.TestCase):
    def test_removes_legacy_list_shaped_special_tokens(self) -> None:
        normalized = normalized_tokenizer_config(
            {"extra_special_tokens": ["<|az|>"], "language": "az"}
        )
        self.assertEqual(normalized, {"language": "az"})

    def test_preserves_supported_special_token_mapping(self) -> None:
        mapping = {"az": "<|az|>"}
        normalized = normalized_tokenizer_config({"extra_special_tokens": mapping})
        self.assertEqual(normalized["extra_special_tokens"], mapping)

    def test_flattens_processor_feature_extractor_for_faster_whisper(self) -> None:
        converted = faster_whisper_preprocessor_config(
            {
                "processor_class": "WhisperProcessor",
                "feature_extractor": {
                    "feature_size": 128,
                    "sampling_rate": 16000,
                },
            }
        )
        self.assertEqual(converted["feature_size"], 128)
        self.assertEqual(converted["processor_class"], "WhisperProcessor")

    def test_standard_and_combined_processor_layouts_are_downloaded(self) -> None:
        self.assertIn("processor_config.json", OPTIONAL_MODEL_FILES)
        self.assertIn("preprocessor_config.json", OPTIONAL_MODEL_FILES)
        self.assertIn("model.safetensors", REQUIRED_MODEL_FILES)


if __name__ == "__main__":
    unittest.main()
