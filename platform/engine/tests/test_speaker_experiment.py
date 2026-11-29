from __future__ import annotations

import unittest

from azcall.speaker_experiment import diarization_from_result


class SpeakerExperimentTests(unittest.TestCase):
    def test_reconstructs_integer_speaker_keys_from_json(self) -> None:
        diarization = diarization_from_result(
            {
                "diarization": {
                    "sample_rate_hz": 8000,
                    "turns": [
                        {"start": 0.0, "end": 1.0, "speaker": 0},
                        {"start": 1.0, "end": 2.0, "speaker": 1},
                    ],
                    "speaker_durations_sec": {"0": 1.0, "1": 1.0},
                    "overlap_intervals": [[0.8, 1.0]],
                    "overlap_duration_sec": 0.2,
                    "strategy": "model",
                }
            }
        )
        self.assertEqual(diarization.speaker_durations_sec, {0: 1.0, 1: 1.0})
        self.assertEqual(diarization.overlap_intervals, [(0.8, 1.0)])

    def test_missing_turns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no diarization"):
            diarization_from_result({"diarization": {}})


if __name__ == "__main__":
    unittest.main()
