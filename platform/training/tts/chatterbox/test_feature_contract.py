import json
from pathlib import Path
import tempfile
import unittest

from feature_contract import ensure_feature_recipe, partition_rows, text_for_tokenizer


class FeatureContractTest(unittest.TestCase):
    def test_initial_dotless_i_fix_matches_inference_workaround(self):
        def upstream(s):
            return (s[0].upper()+s[1:] if s[0].islower() else s).strip()
        self.assertEqual(text_for_tokenizer("ıldırım", upstream, fix_dotless_i=False), "Ildırım")
        self.assertEqual(text_for_tokenizer("ıldırım", upstream, fix_dotless_i=True), "ıldırım")
        for text in ("salam", "necə kömək edim?", "ödəniş", "ünvan"):
            self.assertEqual(text_for_tokenizer(text, upstream, fix_dotless_i=False),
                             text_for_tokenizer(text, upstream, fix_dotless_i=True))

    def test_old_and_fixed_features_cannot_be_mixed_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root/"manifest.jsonl"
            manifest.write_text('{"id":"a"}\n')
            out = root/"features"
            out.mkdir()
            ensure_feature_recipe(out, manifest, language="az", fix_dotless_i=False)
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                ensure_feature_recipe(out, manifest, language="az", fix_dotless_i=True)
            manifest.write_text('{"id":"b"}\n')
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                ensure_feature_recipe(out, manifest, language="az", fix_dotless_i=False)

    def test_unknown_legacy_features_cannot_claim_fixed_recipe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"manifest.jsonl").write_text('{"id":"a"}\n')
            (root/"a.pt").touch()
            with self.assertRaisesRegex(ValueError, "unmarked legacy"):
                ensure_feature_recipe(root, root/"manifest.jsonl", language="az", fix_dotless_i=True)
            recipe = ensure_feature_recipe(root, root/"manifest.jsonl", language="az", fix_dotless_i=False)
            self.assertEqual(recipe["provenance"], "unverified_legacy")

    def test_training_data_is_never_used_as_validation_fallback(self):
        row = {"id": "a", "split": "train", "speaker": "s"}
        with self.assertRaisesRegex(ValueError, "separate nonempty"):
            partition_rows([row], {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            partition_rows([row, {**row, "split": "val"}], {})
        train, val = partition_rows([row, {**row, "id": "b", "split": "val"}], {"s": 3})
        self.assertEqual(train, ["a", "a", "a"])
        self.assertEqual(val, ["b"])

    def test_source_balance_only_repeats_training_and_composes_with_speaker(self):
        rows = [{"id": "q", "split": "train", "speaker": "s", "source": "question"},
                {"id": "r", "split": "train", "speaker": "s", "source": "replay"},
                {"id": "v", "split": "val", "speaker": "s", "source": "question"}]
        train, val = partition_rows(rows, {"s": 2}, {"question": 3})
        self.assertEqual(train.count("q"), 6)
        self.assertEqual(train.count("r"), 2)
        self.assertEqual(val, ["v"])
        with self.assertRaisesRegex(ValueError, "no training examples"):
            partition_rows(rows, {}, {"typo": 3})


if __name__ == "__main__":
    unittest.main()
