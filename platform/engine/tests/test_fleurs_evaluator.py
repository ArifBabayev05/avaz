from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_fleurs_benchmark import evaluate


class FleursEvaluatorTests(unittest.TestCase):
    def test_uses_packet_metadata_instead_of_hardcoded_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            predictions = root / "predictions"
            (packet / "gold").mkdir(parents=True)
            predictions.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "dataset": "google/fleurs",
                        "dataset_revision": "pinned-revision",
                        "configuration": "az_az",
                        "source_split": "test",
                        "source_tsv_sha256": "a" * 64,
                        "selection_strategy": "deterministic-test-selection",
                        "audio_transform": "8khz_mono_pcm16",
                        "license": "CC-BY-4.0",
                        "calls": [
                            {
                                "call_id": "fleurs_01",
                                "source_id": "source-a",
                                "gold_file": "gold/fleurs_01.json",
                                "audio_duration_sec": 1.0,
                                "duration_bucket": "short",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (packet / "gold" / "fleurs_01.json").write_text(
                json.dumps({"segments": [{"text": "Salam dünya"}]}),
                encoding="utf-8",
            )
            (predictions / "fleurs_01.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "source_id": "source-a",
                        "provider": "huggingface_local",
                        "model": "checkpoint-a",
                        "configuration_digest": "config-a",
                        "text": "Salam dünya",
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate(
                packet=packet,
                predictions=predictions,
                label="metadata-test",
            )
            changed_prediction = json.loads(
                (predictions / "fleurs_01.json").read_text(encoding="utf-8")
            )
            changed_prediction["text"] = "Başqa mətn"
            (predictions / "fleurs_01.json").write_text(
                json.dumps(changed_prediction), encoding="utf-8"
            )
            changed_result = evaluate(
                packet=packet,
                predictions=predictions,
                label="metadata-test-changed",
            )

        self.assertEqual(result["source_split"], "test")
        self.assertEqual(result["dataset_revision"], "pinned-revision")
        self.assertEqual(result["source_tsv_sha256"], "a" * 64)
        self.assertEqual(
            result["selection_strategy"], "deterministic-test-selection"
        )
        self.assertEqual(result["dataset"], "google/fleurs")
        self.assertEqual(result["configuration"], "az_az")
        self.assertEqual(result["audio_transform"], "8khz_mono_pcm16")
        self.assertEqual(result["license"], "CC-BY-4.0")
        self.assertEqual(result["micro_wer"], 0.0)
        self.assertEqual(result["source_identity_verified_count"], 1)
        self.assertEqual(len(result["packet_manifest_sha256"]), 64)
        self.assertEqual(
            result["candidate_identity"]["configuration_digests"], ["config-a"]
        )
        self.assertEqual(
            result["candidate_identity"]["providers"], ["huggingface_local"]
        )
        self.assertEqual(result["candidate_identity"]["models"], ["checkpoint-a"])
        self.assertEqual(result["candidate_identity"]["result_count"], 1)
        self.assertTrue(result["candidate_identity"]["configuration_coherent"])
        self.assertEqual(
            result["candidate_identity"]["configuration_digest_coverage"], 1.0
        )
        self.assertEqual(
            len(result["candidate_identity"]["result_set_sha256"]), 64
        )
        self.assertNotEqual(
            result["candidate_identity"]["result_set_sha256"],
            changed_result["candidate_identity"]["result_set_sha256"],
        )

    def test_rejects_mixed_checkpoint_configurations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            predictions = root / "predictions"
            (packet / "gold").mkdir(parents=True)
            predictions.mkdir()
            calls = []
            for index, digest in enumerate(("config-a", "config-b"), start=1):
                call_id = f"fleurs_{index:02d}"
                source_id = f"source-{index}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "gold_file": f"gold/{call_id}.json",
                        "audio_duration_sec": 1.0,
                    }
                )
                (packet / "gold" / f"{call_id}.json").write_text(
                    json.dumps({"segments": [{"text": "Salam"}]}),
                    encoding="utf-8",
                )
                (predictions / f"{call_id}.json").write_text(
                    json.dumps(
                        {
                            "source_id": source_id,
                            "configuration_digest": digest,
                            "text": "Salam",
                        }
                    ),
                    encoding="utf-8",
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "mixes checkpoint"):
                evaluate(
                    packet=packet,
                    predictions=predictions,
                    label="mixed-configurations",
                )

    def test_rejects_prediction_cached_for_different_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            predictions = root / "predictions"
            (packet / "gold").mkdir(parents=True)
            predictions.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "fleurs_01",
                                "source_id": "current-audio",
                                "gold_file": "gold/fleurs_01.json",
                                "audio_duration_sec": 1.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (packet / "gold" / "fleurs_01.json").write_text(
                json.dumps({"segments": [{"text": "Salam dünya"}]}),
                encoding="utf-8",
            )
            (predictions / "fleurs_01.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "source_id": "different-audio",
                        "text": "Salam dünya",
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "source_id does not match.*fleurs_01",
            ):
                evaluate(
                    packet=packet,
                    predictions=predictions,
                    label="mismatched-cache",
                )


if __name__ == "__main__":
    unittest.main()
