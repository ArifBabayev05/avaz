from __future__ import annotations

import unittest

from scripts.build_public_private_calibration import (
    build_public_private_calibration,
)


class PublicPrivateCalibrationBuilderTests(unittest.TestCase):
    def test_builds_transcript_free_micro_and_role_metrics(self) -> None:
        source = {
            "private": True,
            "evaluation_scope": "targeted_cross_model_disagreement_clips",
            "gold_standard": "owner_reviewed_single_annotator",
            "aggregate": {
                "call_count": 2,
                "total_reference_words": 10,
                "total_scored_speech_sec": 4.25,
                "micro_speaker_attributed_word_accuracy": 0.65,
                "micro_numeric_entity_accuracy": 0.9,
                "metrics": {
                    "wer": {"median": 0.2},
                    "speaker_attributed_wer": {"median": 0.3},
                    "non_overlap_wer": {"median": 0.25},
                    "clear_speech_wer": {"median": 0.2},
                    "non_overlap_diarization_error_rate": {"median": 0.1},
                    "overlap_wer": {"mean": 0.6},
                    "overlap_recall": {"count": 1, "mean": 0.75},
                    "numeric_entity_error_rate": {"mean": 0.05},
                },
            },
            "calls": [
                {
                    "call_id": "call_01",
                    "metrics": {
                        "word_errors": {
                            "substitutions": 1,
                            "deletions": 0,
                            "insertions": 0,
                            "reference_words": 4,
                        },
                        "non_overlap_word_errors": {
                            "substitutions": 0,
                            "deletions": 0,
                            "insertions": 0,
                            "reference_words": 3,
                        },
                        "clear_speech_word_errors": {
                            "substitutions": 0,
                            "deletions": 0,
                            "insertions": 0,
                            "reference_words": 2,
                        },
                        "diarization": {"coarse_timing_excluded_sec": 1.25},
                    },
                },
                {
                    "call_id": "call_02",
                    "metrics": {
                        "word_errors": {
                            "substitutions": 1,
                            "deletions": 1,
                            "insertions": 0,
                            "reference_words": 6,
                        },
                        "non_overlap_word_errors": {
                            "substitutions": 1,
                            "deletions": 0,
                            "insertions": 0,
                            "reference_words": 2,
                        },
                        "clear_speech_word_errors": {
                            "substitutions": 1,
                            "deletions": 0,
                            "insertions": 0,
                            "reference_words": 2,
                        },
                        "diarization": {"coarse_timing_excluded_sec": 0.75},
                    },
                },
            ],
        }

        result = build_public_private_calibration(
            source, model_label="Measured ensemble", written_reference_words=9
        )

        self.assertEqual(result["metrics"]["micro_word_accuracy"], 0.7)
        self.assertEqual(
            result["metrics"]["micro_speaker_attributed_accuracy"], 0.65
        )
        self.assertEqual(result["metrics"]["micro_numeric_accuracy"], 0.9)
        self.assertEqual(result["metrics"]["median_word_accuracy"], 0.8)
        self.assertEqual(
            result["metrics"]["median_speaker_attributed_accuracy"], 0.7
        )
        self.assertEqual(
            result["metrics"]["median_non_overlap_role_accuracy"], 0.9
        )
        self.assertEqual(
            result["metrics"]["micro_non_overlap_word_accuracy"], 0.8
        )
        self.assertEqual(
            result["metrics"]["median_non_overlap_word_accuracy"], 0.75
        )
        self.assertEqual(
            result["metrics"]["micro_clear_speech_word_accuracy"], 0.75
        )
        self.assertEqual(
            result["metrics"]["median_clear_speech_word_accuracy"], 0.8
        )
        self.assertEqual(result["metrics"]["mean_overlap_word_accuracy"], 0.4)
        self.assertEqual(result["metrics"]["mean_precise_overlap_recall"], 0.75)
        self.assertEqual(result["summary"]["coarse_timing_excluded_sec"], 2.0)
        self.assertEqual(result["summary"]["precise_overlap_timing_call_count"], 1)
        self.assertEqual(result["summary"]["reference_evaluation_tokens"], 10)
        self.assertNotIn("calls", result)


if __name__ == "__main__":
    unittest.main()
