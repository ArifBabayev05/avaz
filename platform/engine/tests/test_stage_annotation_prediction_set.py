from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.stage_annotation_prediction_set import stage_prediction_set


class StageAnnotationPredictionSetTests(unittest.TestCase):
    def test_stages_matching_results_with_local_audio_paths(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            predictions = root / "predictions"
            audio = root / "audio"
            output = root / "output"
            predictions.mkdir()
            audio.mkdir()
            (predictions / "operator-call.json").write_text(
                json.dumps(
                    {
                        "source_id": "a" * 16,
                        "audio": {"path": "job://old", "duration_sec": 1.0},
                    }
                ),
                encoding="utf-8",
            )
            with wave.open(str(audio / "operator-call.wav"), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x00\x00" * 8000)

            manifest = stage_prediction_set(predictions, audio, output)

            staged = json.loads((output / "call_01.json").read_text())
            self.assertEqual(manifest["prediction_count"], 1)
            self.assertEqual(
                staged["audio"]["path"], str((audio / "operator-call.wav").resolve())
            )
            self.assertTrue((output / "staging-manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
