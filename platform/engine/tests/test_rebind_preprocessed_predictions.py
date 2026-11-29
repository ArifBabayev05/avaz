from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.rebind_preprocessed_predictions import rebind_predictions


class RebindPreprocessedPredictionsTests(unittest.TestCase):
    def test_rebinding_requires_matching_processed_audio_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "source"
            processed = root / "processed"
            predictions = root / "predictions"
            output = root / "output"
            source.mkdir()
            (processed / "audio").mkdir(parents=True)
            predictions.mkdir()
            audio = processed / "audio" / "call_01.wav"
            audio.write_bytes(b"processed")
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            provenance = {
                "reference_source_id": "reference-source",
                "processed_audio_sha256": digest,
                "transform": "test-transform",
            }
            (source / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {"call_id": "call_01", "source_id": "reference-source"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (processed / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": digest[:16],
                                "audio_file": "audio/call_01.wav",
                                "preprocessing_provenance": provenance,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (predictions / "call_01.json").write_text(
                json.dumps(
                    {
                        "source_id": digest[:16],
                        "preprocessing_provenance": provenance,
                        "text": "salam",
                    }
                ),
                encoding="utf-8",
            )

            result = rebind_predictions(
                source_packet=source,
                processed_packet=processed,
                predictions=predictions,
                output=output,
            )
            rebound = json.loads(
                (output / "call_01.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["call_count"], 1)
            self.assertEqual(rebound["source_id"], "reference-source")
            self.assertEqual(
                rebound["evaluation_audio_binding"]["processed_source_id"],
                digest[:16],
            )

            prediction = json.loads(
                (predictions / "call_01.json").read_text(encoding="utf-8")
            )
            prediction["preprocessing_provenance"]["transform"] = "other"
            (predictions / "call_01.json").write_text(
                json.dumps(prediction), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                rebind_predictions(
                    source_packet=source,
                    processed_packet=processed,
                    predictions=predictions,
                    output=output,
                )


if __name__ == "__main__":
    unittest.main()
