from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.stt_benchmark import (
    compare_predictions,
    load_candidates,
    packet_audio,
    summarize_predictions,
)


def prediction(source_id: str, text: str, elapsed: float = 1.0) -> dict:
    return {
        "source_id": source_id,
        "transcript": {
            "audio_duration_sec": 10.0,
            "elapsed_sec": elapsed,
            "real_time_factor": elapsed / 10.0,
            "segments": [{"text": text}],
        },
    }


class SttBenchmarkTests(unittest.TestCase):
    def test_loads_candidate_registry(self) -> None:
        registry = Path(__file__).parents[1] / "stt-candidates.json"
        candidates = load_candidates(registry)
        self.assertIn("localdoc-azerbaijani-whisper-turbo", candidates)
        self.assertEqual(
            candidates["elevenlabs-scribe-v2"].language_code,
            "aze",
        )
        self.assertEqual(
            candidates["samil24-azerbaijani-whisper-medium"].runtime,
            "transformers-or-converted-ct2",
        )

    def test_packet_audio_preserves_declared_source_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio").mkdir()
            (root / "audio/call_01.wav").write_bytes(b"wav")
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "0123456789abcdef",
                                "audio_file": "audio/call_01.wav",
                                "audio_duration_sec": 3.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rows = packet_audio(root)
        self.assertEqual(rows[0]["source_id"], "0123456789abcdef")
        self.assertEqual(rows[0]["duration_sec"], 3.0)

    def test_comparison_is_explicitly_agreement_not_accuracy(self) -> None:
        result = compare_predictions(
            prediction("0123456789abcdef", "salam necəsiniz"),
            prediction("0123456789abcdef", "salam necəsiz"),
        )
        self.assertLess(result["token_agreement"], 1.0)
        summary = summarize_predictions(
            [prediction("0123456789abcdef", "salam", elapsed=2.0)]
        )
        self.assertEqual(summary["real_time_factor"], 0.2)
        self.assertEqual(summary["accuracy_status"], "awaiting_adjudicated_gold")

    def test_rejects_cross_source_comparison(self) -> None:
        with self.assertRaisesRegex(ValueError, "same source_id"):
            compare_predictions(
                prediction("aaaaaaaaaaaaaaaa", "salam"),
                prediction("bbbbbbbbbbbbbbbb", "salam"),
            )

    def test_comparison_accepts_text_only_candidate_output(self) -> None:
        result = compare_predictions(
            {
                "source_id": "0123456789abcdef",
                "text": "salam necəsiniz",
            },
            prediction("0123456789abcdef", "salam necəsiniz"),
        )
        self.assertEqual(result["token_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
