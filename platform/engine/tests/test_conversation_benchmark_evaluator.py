from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_conversation_benchmark import evaluate


class ConversationBenchmarkEvaluatorTests(unittest.TestCase):
    def test_rejects_prediction_cached_for_different_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            predictions = root / "predictions"
            packet.mkdir()
            predictions.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "benchmark_type": "conversation_test",
                        "calls": [
                            {
                                "call_id": "conversation_01",
                                "source_id": "current-audio",
                                "gold_file": "gold/conversation_01.json",
                                "condition": "test",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (predictions / "conversation_01.json").write_text(
                json.dumps(
                    {
                        "source_id": "different-audio",
                        "transcript": {"segments": []},
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "source_id does not match.*conversation_01",
            ):
                evaluate(
                    packet=packet,
                    predictions=predictions,
                    label="mismatched-cache",
                )


if __name__ == "__main__":
    unittest.main()
