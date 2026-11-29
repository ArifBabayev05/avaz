from __future__ import annotations

import unittest

from azcall.models import DiarizationResult, SpeakerTurn
from azcall.transcription import speech_windows


class SpeechWindowTests(unittest.TestCase):
    def test_long_speech_is_split_with_overlap(self) -> None:
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(2.0, 43.0, 0)],
            speaker_durations_sec={0: 41.0},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )
        windows = speech_windows(diarization, 45.0, max_seconds=18.0)
        self.assertGreaterEqual(len(windows), 3)
        self.assertTrue(all(end - start <= 18.001 for start, end in windows))
        self.assertAlmostEqual(windows[0][0], 1.8)

    def test_nearby_speakers_share_one_window(self) -> None:
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(1.0, 3.0, 0), SpeakerTurn(3.4, 5.0, 1)],
            speaker_durations_sec={0: 2.0, 1: 1.6},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )
        self.assertEqual(len(speech_windows(diarization, 6.0)), 1)


if __name__ == "__main__":
    unittest.main()
