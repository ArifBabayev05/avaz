from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_transformers_whisper_candidate import (
    _artifact_identity,
    _load_cached_result,
    _prompt_text,
    _runtime,
)


class _Availability:
    def __init__(self, available: bool):
        self.available = available

    def is_available(self) -> bool:
        return self.available


class _Cuda(_Availability):
    def __init__(self, available: bool, bf16: bool):
        super().__init__(available)
        self.bf16 = bf16

    def is_bf16_supported(self) -> bool:
        return self.bf16


class _Backends:
    def __init__(self, mps: bool):
        self.mps = _Availability(mps)


class _Torch:
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self, *, cuda: bool, mps: bool, bf16: bool = False):
        self.cuda = _Cuda(cuda, bf16)
        self.backends = _Backends(mps)


class TransformersWhisperCandidateRunnerTests(unittest.TestCase):
    def test_auto_runtime_prefers_stable_supported_types(self) -> None:
        self.assertEqual(
            _runtime(_Torch(cuda=True, mps=True, bf16=True), "auto", "auto"),
            ("cuda:0", "bfloat16", "bfloat16"),
        )
        self.assertEqual(
            _runtime(_Torch(cuda=False, mps=True), "auto", "auto"),
            ("mps", "float32", "float32"),
        )
        self.assertEqual(
            _runtime(_Torch(cuda=False, mps=False), "auto", "auto"),
            ("cpu", "float32", "float32"),
        )

    def test_mps_rejects_bfloat16(self) -> None:
        with self.assertRaisesRegex(ValueError, "MPS.*bfloat16"):
            _runtime(_Torch(cuda=False, mps=True), "mps", "bfloat16")

    def test_local_artifact_fingerprint_changes_with_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}", encoding="utf-8")
            weights = root / "model.safetensors"
            weights.write_bytes(b"first")
            first = _artifact_identity(str(root), None)
            weights.write_bytes(b"second")
            second = _artifact_identity(str(root), None)
            self.assertNotEqual(
                first["fingerprint_sha256"], second["fingerprint_sha256"]
            )

    def test_cache_requires_exact_configuration_digest(self) -> None:
        task = {"call_id": "call_01", "source_id": "source-a"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(
                json.dumps(
                    {
                        **task,
                        "configuration_digest": "config-a",
                        "text": "salam",
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(
                _load_cached_result(
                    path, task=task, configuration_digest="config-a"
                )
            )
            self.assertIsNone(
                _load_cached_result(
                    path, task=task, configuration_digest="config-b"
                )
            )

    def test_prompt_file_is_normalized_and_hashed_without_embedding_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.txt"
            path.write_text("Kontakt.\n  Çağrı mərkəzi.\n", encoding="utf-8")
            text, identity = _prompt_text(None, str(path))
            self.assertEqual(text, "Kontakt. Çağrı mərkəzi.")
            self.assertTrue(identity["enabled"])
            self.assertEqual(identity["word_count"], 3)
            self.assertNotIn(text, identity.values())

    def test_prompt_sources_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "either"):
            _prompt_text("Kontakt", "prompt.txt")

    def test_public_prompt_has_non_gold_content_addressed_provenance(self) -> None:
        engine_root = Path(__file__).resolve().parents[1]
        prompt_path = engine_root / "experiments/public-domain-prompt-v1.txt"
        provenance = json.loads(
            (
                engine_root
                / "experiments/public-domain-prompt-v1.provenance.json"
            ).read_text(encoding="utf-8")
        )
        prompt, identity = _prompt_text(None, str(prompt_path))
        self.assertFalse(provenance["gold_used"])
        self.assertFalse(provenance["private_audio_used"])
        self.assertEqual(provenance["term_count"], 17)
        self.assertEqual(len(provenance["terms"]), 17)
        self.assertEqual(
            provenance["prompt_normalized_sha256"], identity["sha256"]
        )
        self.assertTrue(
            all(term.casefold() in prompt.casefold() for term in provenance["terms"])
        )
        self.assertTrue(
            all(
                source["url"].startswith("https://kontakt.az/")
                for source in provenance["public_sources"]
            )
        )
        terms = {term.casefold() for term in provenance["terms"]}
        self.assertTrue(
            all(
                supported.casefold() in terms
                for source in provenance["public_sources"]
                for supported in source["supports"]
            )
        )


if __name__ == "__main__":
    unittest.main()
