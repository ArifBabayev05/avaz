from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.prediction_set_validation import read_source_verified_json


class PredictionSetValidationTests(unittest.TestCase):
    def test_reads_matching_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(
                json.dumps({"source_id": "0123456789abcdef", "text": "salam"}),
                encoding="utf-8",
            )

            result = read_source_verified_json(
                path,
                expected_source_id="0123456789abcdef",
                artifact="Candidate test",
            )

        self.assertEqual(result["text"], "salam")

    def test_rejects_mismatched_or_missing_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(json.dumps({"text": "salam"}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                read_source_verified_json(
                    path,
                    expected_source_id="0123456789abcdef",
                    artifact="Candidate test",
                )

    def test_rejects_missing_expected_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(
                json.dumps({"source_id": "0123456789abcdef"}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "Missing expected source_id"):
                read_source_verified_json(
                    path,
                    expected_source_id="",
                    artifact="Candidate test",
                )


if __name__ == "__main__":
    unittest.main()
