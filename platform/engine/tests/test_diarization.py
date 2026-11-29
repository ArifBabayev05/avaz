from __future__ import annotations

import unittest

import numpy as np

from azcall.diarization import (
    PyannoteOverlapDetector,
    _probability_mask_to_intervals,
    _stereo_channel_diarization,
    has_separate_stereo_channels,
)


class StereoRoutingTests(unittest.TestCase):
    def test_dual_mono_is_not_treated_as_two_speakers(self) -> None:
        signal = np.arange(2000, dtype="int16")
        dual_mono = np.column_stack([signal, signal])
        self.assertFalse(has_separate_stereo_channels(dual_mono))

    def test_distinct_channels_are_detected(self) -> None:
        time = np.arange(8000) / 8000
        stereo = np.column_stack(
            [
                (np.sin(2 * np.pi * 180 * time) * 7000).astype("int16"),
                (np.sin(2 * np.pi * 410 * time) * 7000).astype("int16"),
            ]
        )
        self.assertTrue(has_separate_stereo_channels(stereo))

    def test_channel_vad_produces_auditable_channel_turns(self) -> None:
        sample_rate = 8000
        rng = np.random.default_rng(2)
        time = np.arange(sample_rate * 2) / sample_rate
        carrier = sum(
            np.sin(2 * np.pi * frequency * time)
            for frequency in (120, 240, 360, 600, 900)
        )
        envelope = (0.5 + 0.5 * np.sin(2 * np.pi * 4 * time)) * (
            0.7 + 0.3 * np.sin(2 * np.pi * 2.3 * time)
        )
        speech_like = np.clip(
            carrier * envelope * 2200 + rng.normal(0, 200, time.size),
            -32767,
            32767,
        ).astype("int16")
        stereo = np.zeros((time.size, 2), dtype="int16")
        stereo[:sample_rate, 0] = speech_like[:sample_rate]
        stereo[sample_rate:, 1] = speech_like[sample_rate:]
        result = _stereo_channel_diarization(stereo, sample_rate)
        self.assertEqual(result.strategy, "stereo_channels")
        self.assertEqual({turn.speaker for turn in result.turns}, {0, 1})

    def test_sub_frame_stereo_is_safe(self) -> None:
        result = _stereo_channel_diarization(
            np.zeros((80, 2), dtype="int16"), sample_rate=8000
        )
        self.assertEqual(result.strategy, "stereo_channels")
        self.assertEqual(result.turns, [])
        self.assertEqual(result.speaker_durations_sec, {0: 0.0, 1: 0.0})


class ProbabilisticOverlapTests(unittest.TestCase):
    def test_short_gaps_are_merged_and_short_bursts_are_rejected(self) -> None:
        intervals = _probability_mask_to_intervals(
            np.array(
                [False, True, True, False, True, True, False, False, True]
            ),
            0.1,
            min_duration_on=0.25,
            min_duration_off=0.15,
            duration_sec=0.9,
        )
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0][0], 0.1)
        self.assertAlmostEqual(intervals[0][1], 0.6)

    def test_detector_uses_soft_powerset_overlap_probability(self) -> None:
        logits = np.full((1, 3, 7), -10.0, dtype=np.float32)
        logits[0, 0, 1] = 10.0
        logits[0, 1:, 4] = 10.0

        class FakeSession:
            def run(self, *_args, **_kwargs):
                return [logits]

        detector = object.__new__(PyannoteOverlapDetector)
        detector._session = FakeSession()
        detector.sample_rate = 10
        detector.window_size = 10
        detector.receptive_field_shift = 2
        detector.window_shift = 10
        detector.probability_threshold = 0.2
        detector.min_duration_on = 0.0
        detector.min_duration_off = 0.0
        detector._input_name = "x"

        intervals = detector.process(np.ones(10, dtype=np.float32))
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0][0], 0.2)
        self.assertAlmostEqual(intervals[0][1], 0.6)


if __name__ == "__main__":
    unittest.main()
