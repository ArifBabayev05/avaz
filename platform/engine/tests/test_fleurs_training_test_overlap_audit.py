from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_fleurs_training_test_overlap import audit


class FleursTrainingTestOverlapAuditTests(unittest.TestCase):
    def _fixture(self, root: Path, *, contaminate: bool) -> tuple[Path, Path, Path]:
        training = root / "training"
        packet = root / "packet"
        audio = root / "source-audio"
        training.mkdir()
        (packet / "gold").mkdir(parents=True)
        audio.mkdir()
        source_bytes = b"public-test-audio"
        (audio / "test.wav").write_bytes(source_bytes)
        test_hash = hashlib.sha256(source_bytes).hexdigest()
        row = {
            "source_audio_sha256": test_hash if contaminate else "f" * 64,
            "source_group_id": (
                "fleurs-recording:test.wav"
                if contaminate
                else "fleurs-recording:train.wav"
            ),
            "text": "Eyni açıq mətn",
        }
        (training / "manifest.json").write_text(
            json.dumps({"input_fingerprint_sha256": "a" * 64}), encoding="utf-8"
        )
        (training / "train.jsonl").write_text(
            json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (training / "validation.jsonl").write_text("", encoding="utf-8")
        (packet / "tasks.json").write_text(
            json.dumps(
                {
                    "calls": [
                        {
                            "call_id": "fleurs_01",
                            "gold_file": "gold/fleurs_01.json",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (packet / "gold/fleurs_01.json").write_text(
            json.dumps(
                {
                    "source": {"original_audio_file": "test.wav"},
                    "segments": [{"text": "Eyni açıq mətn"}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return training, packet, audio

    def test_reports_text_overlap_without_calling_it_audio_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            training, packet, audio = self._fixture(
                Path(temporary), contaminate=False
            )
            result = audit(
                training_set=training, test_packet=packet, test_audio_dir=audio
            )
        self.assertTrue(result["independent_audio_pass"])
        self.assertFalse(result["training_contamination"])
        self.assertEqual(result["normalized_text_overlap_count"], 1)
        self.assertEqual(result["audio_sha256_overlap_count"], 0)

    def test_detects_exact_source_audio_and_filename_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            training, packet, audio = self._fixture(
                Path(temporary), contaminate=True
            )
            result = audit(
                training_set=training, test_packet=packet, test_audio_dir=audio
            )
        self.assertFalse(result["independent_audio_pass"])
        self.assertTrue(result["training_contamination"])
        self.assertEqual(result["audio_sha256_overlap_call_ids"], ["fleurs_01"])
        self.assertEqual(
            result["original_filename_overlap_call_ids"], ["fleurs_01"]
        )


if __name__ == "__main__":
    unittest.main()
