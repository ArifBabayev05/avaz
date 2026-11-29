from __future__ import annotations

import unittest

from azcall.sortformer_diarization import (
    apply_guarded_candidate,
    candidate_quality_signals,
    select_equal_turn_recovery_turns,
    select_postprocessed_turns,
    select_recovery_turns,
)


def baseline_result() -> dict:
    words = [
        {
            "start": 0.1,
            "end": 0.4,
            "text": "Salam",
            "speaker": "old-a",
            "role": "operator",
            "overlap": False,
        },
        {
            "start": 0.5,
            "end": 0.8,
            "text": "buyurun",
            "speaker": "old-a",
            "role": "operator",
            "overlap": False,
        },
        {
            "start": 1.0,
            "end": 1.4,
            "text": "kömək",
            "speaker": "old-b",
            "role": "customer",
            "overlap": False,
        },
    ]
    return {
        "source_id": "source-a",
        "role_identity": {"verified": True, "source": "pbx_channel"},
        "role_mapping": {"old-a": "operator", "old-b": "customer"},
        "transcript": {
            "text": "Salam buyurun kömək",
            "segments": [
                {
                    "start": 0.1,
                    "end": 1.4,
                    "speaker": "old-a",
                    "role": "operator",
                    "text": "Salam buyurun kömək",
                    "words": words,
                }
            ],
        },
        "diarization": {"strategy": "baseline", "turns": []},
    }


class SortformerDiarizationTests(unittest.TestCase):
    def test_postprocessing_guard_rejects_a_new_primary_turn(self) -> None:
        conservative = [
            {"start": 0.0, "end": 1.0, "speaker": "speaker_0"},
            {"start": 0.8, "end": 1.8, "speaker": "speaker_1"},
        ]
        primary = [
            *conservative,
            {"start": 2.0, "end": 2.4, "speaker": "speaker_1"},
        ]

        turns, selection = select_postprocessed_turns(primary, conservative)

        self.assertEqual(turns, conservative)
        self.assertEqual(selection["selected"], "conservative")
        self.assertEqual(
            selection["rejection_reasons"], ["primary_increases_turn_count"]
        )

    def test_postprocessing_guard_accepts_extended_existing_turns(self) -> None:
        conservative = [
            {"start": 0.1, "end": 1.0, "speaker": "speaker_0"},
            {"start": 0.9, "end": 1.8, "speaker": "speaker_1"},
        ]
        primary = [
            {"start": 0.0, "end": 1.1, "speaker": "speaker_0"},
            {"start": 0.8, "end": 1.9, "speaker": "speaker_1"},
        ]

        turns, selection = select_postprocessed_turns(primary, conservative)

        self.assertEqual(turns, primary)
        self.assertEqual(selection["selected"], "primary")
        self.assertEqual(selection["rejection_reasons"], [])

    def test_quality_signals_use_union_coverage_and_activity_share(self) -> None:
        candidate = {
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 1.2, "speaker": "speaker_0"},
                    {"start": 0.8, "end": 1.6, "speaker": "speaker_1"},
                ]
            }
        }
        self.assertEqual(
            candidate_quality_signals(candidate, 2.0),
            {
                "speaker_count": 2,
                "speech_coverage": 0.8,
                "second_speaker_activity_share": 0.4,
            },
        )

    def test_recovery_guard_accepts_extended_existing_activity(self) -> None:
        established = [
            {"start": 0.2, "end": 1.0, "speaker": "speaker_0"},
            {"start": 0.8, "end": 1.2, "speaker": "speaker_1"},
        ]
        recovery = [
            {"start": 0.0, "end": 1.1, "speaker": "speaker_0"},
            {"start": 0.7, "end": 1.4, "speaker": "speaker_1"},
        ]

        turns, selection = select_recovery_turns(recovery, established)

        self.assertEqual(turns, recovery)
        self.assertEqual(selection["selected"], "recovery")
        self.assertEqual(selection["rejection_reasons"], [])

    def test_recovery_guard_rejects_new_turn_or_speaker(self) -> None:
        established = [
            {"start": 0.2, "end": 1.0, "speaker": "speaker_0"},
        ]
        recovery = [
            *established,
            {"start": 1.2, "end": 1.4, "speaker": "speaker_1"},
        ]

        turns, selection = select_recovery_turns(recovery, established)

        self.assertEqual(turns, established)
        self.assertEqual(selection["selected"], "established")
        self.assertEqual(
            selection["rejection_reasons"],
            [
                "recovery_increases_turn_count",
                "recovery_changes_active_speakers",
            ],
        )

    def test_equal_turn_recovery_rejects_a_removed_turn(self) -> None:
        established = [
            {"start": 0.0, "end": 0.8, "speaker": "speaker_0"},
            {"start": 0.7, "end": 1.4, "speaker": "speaker_1"},
        ]
        recovery = [
            {"start": 0.0, "end": 1.6, "speaker": "speaker_0"},
        ]

        turns, selection = select_equal_turn_recovery_turns(
            recovery, established
        )

        self.assertEqual(turns, established)
        self.assertEqual(selection["selected"], "established")
        self.assertIn(
            "recovery_changes_turn_count", selection["rejection_reasons"]
        )

    def test_guarded_candidate_uses_equal_turn_recovery_for_diarization(self) -> None:
        baseline = baseline_result()
        primary_turns = [
            {"start": 0.0, "end": 0.9, "speaker": "speaker_0"},
            {"start": 0.8, "end": 1.6, "speaker": "speaker_1"},
        ]
        recovery_turns = [
            {"start": 0.0, "end": 1.0, "speaker": "speaker_0"},
            {"start": 0.7, "end": 1.8, "speaker": "speaker_1"},
        ]
        candidate = {
            "model": "nvidia/test",
            "diarization": {
                "turns": primary_turns,
                "overlap_intervals": [[0.8, 0.9]],
                "speaker_count": 2,
            },
            "recovery_postprocessing_selection": {
                "selected": "recovery",
                "strategy": "upstream-test",
            },
            "recovery_diarization": {
                "turns": recovery_turns,
                "overlap_intervals": [[0.7, 1.0]],
                "speaker_count": 2,
            },
        }

        result, selection = apply_guarded_candidate(
            baseline, candidate, duration_sec=2.0
        )

        self.assertEqual(selection["selected"], "sortformer_recovery")
        self.assertEqual(result["diarization"]["turns"], recovery_turns)
        self.assertTrue(selection["recovery_speaker_attribution_preserved"])
        self.assertEqual(
            [
                word["speaker"]
                for word in result["transcript"]["segments"][0]["words"]
            ],
            ["speaker_0", "speaker_0", "speaker_1"],
        )

    def test_guarded_candidate_changes_only_speaker_evidence(self) -> None:
        baseline = baseline_result()
        candidate = {
            "model": "nvidia/test",
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 0.9, "speaker": "speaker_0"},
                    {"start": 0.7, "end": 1.8, "speaker": "speaker_1"},
                ],
                "overlap_intervals": [[0.7, 0.9]],
                "speaker_count": 2,
            },
        }
        enhanced, selection = apply_guarded_candidate(
            baseline, candidate, duration_sec=2.0
        )

        self.assertEqual(selection["selected"], "sortformer")
        self.assertEqual(
            enhanced["transcript"]["text"], baseline["transcript"]["text"]
        )
        before_words = baseline["transcript"]["segments"][0]["words"]
        after_words = enhanced["transcript"]["segments"][0]["words"]
        self.assertEqual(
            [(word["text"], word["start"], word["end"], word["role"]) for word in after_words],
            [(word["text"], word["start"], word["end"], word["role"]) for word in before_words],
        )
        self.assertEqual(
            [word["speaker"] for word in after_words],
            ["speaker_0", "speaker_0", "speaker_1"],
        )
        self.assertEqual(
            enhanced["role_mapping"],
            {"speaker_0": "operator", "speaker_1": "customer"},
        )
        self.assertEqual(enhanced["role_identity"], baseline["role_identity"])
        self.assertEqual(
            enhanced["diarization"]["strategy"],
            "guarded_nvidia_streaming_sortformer_4spk_v2_1",
        )

    def test_guard_rejection_returns_unchanged_copy(self) -> None:
        baseline = baseline_result()
        candidate = {
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 0.4, "speaker": "speaker_0"},
                    {"start": 1.8, "end": 1.9, "speaker": "speaker_1"},
                ],
                "overlap_intervals": [],
            }
        }
        result, selection = apply_guarded_candidate(
            baseline, candidate, duration_sec=2.0
        )
        self.assertEqual(selection["selected"], "baseline")
        self.assertIn("insufficient_speech_coverage", selection["rejection_reasons"])
        self.assertEqual(result, baseline)
        self.assertIsNot(result, baseline)

    def test_guarded_recovery_changes_only_diarization_evidence(self) -> None:
        baseline = baseline_result()
        candidate = {
            "model": "nvidia/test",
            "diarization": {
                "turns": [
                    {"start": 0.1, "end": 1.1, "speaker": "speaker_0"},
                ],
                "overlap_intervals": [],
            },
            "recovery_postprocessing_selection": {
                "selected": "recovery",
                "strategy": "test-recovery-guard",
            },
            "recovery_diarization": {
                "turns": [
                    {"start": 0.0, "end": 1.5, "speaker": "speaker_0"},
                ],
                "overlap_intervals": [],
                "speaker_count": 1,
            },
        }

        result, selection = apply_guarded_candidate(
            baseline, candidate, duration_sec=2.0
        )

        self.assertEqual(selection["selected"], "sortformer_recovery")
        self.assertTrue(selection["speaker_attribution_preserved"])
        self.assertEqual(result["transcript"], baseline["transcript"])
        self.assertEqual(result["role_mapping"], baseline["role_mapping"])
        self.assertEqual(
            result["diarization"]["strategy"],
            "guarded_sortformer_diarization_only_recovery_v1",
        )


if __name__ == "__main__":
    unittest.main()
