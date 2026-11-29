from __future__ import annotations

import unittest

from azcall.evaluation import (
    aggregate_evaluations,
    edit_counts,
    evaluate_diarization,
    evaluate_prediction,
    evaluation_words,
    numeric_entities,
    prediction_has_time_alignment,
    validate_gold,
)


class EvaluationTests(unittest.TestCase):
    def test_explicit_text_only_capability_overrides_fabricated_segment_timing(self) -> None:
        prediction = {
            "evaluation_capabilities": {"time_alignment": False},
            "transcript": {
                "segments": [{"start": 0.0, "end": 12.0, "text": "Salam"}]
            },
        }

        self.assertFalse(prediction_has_time_alignment(prediction))

    def test_string_speaker_ids_are_supported_in_diarization(self) -> None:
        prediction = {
            "role_mapping": {"agent": "operator"},
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 1.0, "speaker": "agent"},
                ]
            },
            "transcript": {"segments": []},
        }
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 2,
            "source_id": "a" * 16,
            "annotator": "reviewer-a",
            "review_status": "draft",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["diarization"]["diarization_error_rate"], 0.0)

    @staticmethod
    def _prediction(
        turns: list[dict], role_mapping: dict[int, str]
    ) -> dict:
        return {
            "operator_name": None,
            "role_mapping": role_mapping,
            "diarization": {"turns": turns},
            "transcript": {"segments": []},
        }

    def test_edit_counts_reports_substitution_deletion_and_insertion(self) -> None:
        result = edit_counts(
            ["salam", "necə", "kömək", "edim"],
            ["salam", "sizə", "kömək", "edim", "indi"],
        )
        self.assertEqual(result.substitutions, 1)
        self.assertEqual(result.insertions, 1)
        self.assertEqual(result.deletions, 0)
        self.assertEqual(result.rate, 0.5)

    def test_text_only_provider_output_is_scored_for_wer(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam buyurun",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        prediction = {
            "source_id": "0123456789abcdef",
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "text": "Salam buyurun",
                        "role": "unknown",
                        "words": [],
                    }
                ]
            },
        }
        result = evaluate_prediction(prediction, gold)
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["speaker_attributed_wer"], 1.0)

    def test_transcript_text_fallback_is_scored_when_segments_are_empty(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam buyurun",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {"text": "Salam buyurun", "segments": []},
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["speaker_attributed_wer"], 1.0)
        self.assertIsNone(result["overlap_wer"])
        self.assertIsNone(result["non_overlap_wer"])
        self.assertIsNone(result["clear_speech_wer"])

    def test_spoken_numbers_match_digit_gold(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": "45 manat 25 qəpik",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "role": "customer",
                        "text": "qırx beş manat iyirmi beş qəpik",
                        "words": [],
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["numeric_entity_error_rate"], 0.0)

    def test_spoken_phone_groups_match_digit_stream(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": "477 63 14",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "role": "customer",
                        "text": "dörd yetmiş yeddi altmış üç on dörd",
                        "words": [],
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["numeric_entity_error_rate"], 0.0)

    def test_suffixed_spoken_date_matches_suffixed_digits(self) -> None:
        self.assertEqual(
            evaluation_words("oktyabrın iyirmi üçündə"),
            evaluation_words("oktyabrın 23ündə"),
        )
        self.assertEqual(
            evaluation_words("ayın altısında"),
            evaluation_words("ayın 6sında"),
        )

    def test_spacing_variants_do_not_count_as_word_errors(self) -> None:
        self.assertEqual(
            evaluation_words("çox sağ olun elə bil ki"),
            evaluation_words("çox sağolun elə bilki"),
        )

    def test_detached_digit_ordinal_suffix_matches_hyphenated_form(self) -> None:
        self.assertEqual(
            evaluation_words("2027 ci ilin may ayı"),
            evaluation_words("2027-ci ilin may ayı"),
        )

    def test_idiomatic_bir_is_not_a_numeric_entity(self) -> None:
        tokens = evaluation_words("bir qədər gözləyin bir daha yoxlayım")

        self.assertEqual(numeric_entities(tokens), [])

    def test_word_timestamps_keep_spoken_number_context(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": "477 63 14",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        spoken = "dörd yetmiş yeddi altmış üç on dörd".split()
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "role": "customer",
                        "words": [
                            {
                                "start": index * 0.2,
                                "end": (index + 1) * 0.2,
                                "role": "customer",
                                "text": word,
                            }
                            for index, word in enumerate(spoken)
                        ],
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["speaker_attributed_wer"], 0.0)
        self.assertEqual(result["numeric_entity_error_rate"], 0.0)

    def test_speaker_error_is_visible_when_words_are_correct(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 0.8,
                    "role": "operator",
                    "text": "Salam buyurun",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 1.0,
                    "end": 1.8,
                    "role": "customer",
                    "text": "Ödəniş etmişəm",
                    "overlap": False,
                    "unintelligible": False,
                },
            ]
        }
        prediction = {
            "source_id": "0123456789abcdef",
            "operator_name": None,
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {"start": 0.0, "end": 0.3, "text": " Salam", "role": "customer"},
                            {"start": 0.3, "end": 0.6, "text": " buyurun", "role": "customer"},
                            {"start": 1.0, "end": 1.3, "text": " Ödəniş", "role": "customer"},
                            {"start": 1.3, "end": 1.7, "text": " etmişəm", "role": "customer"},
                        ]
                    }
                ]
            },
        }
        result = evaluate_prediction(prediction, gold)
        self.assertEqual(result["evaluation_status"], "provisional")
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["speaker_attributed_wer"], 0.5)

    def test_overlap_transcript_and_role_errors_are_reported_separately(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.5,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": True,
                    "unintelligible": False,
                },
                {
                    "start": 1.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": "Bəli",
                    "overlap": True,
                    "unintelligible": False,
                },
            ],
        }
        prediction = {
            "source_id": "0123456789abcdef",
            "operator_name": None,
            "role_mapping": {"0": "operator", "1": "customer"},
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 1.5, "speaker": 0},
                    {"start": 1.0, "end": 2.0, "speaker": 1},
                ]
            },
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "start": 0.2,
                                "end": 0.6,
                                "text": " Salam",
                                "role": "operator",
                                "overlap": True,
                            },
                            {
                                "start": 1.1,
                                "end": 1.4,
                                "text": " Bəli",
                                "role": None,
                                "overlap": True,
                            },
                        ]
                    }
                ]
            },
        }

        result = evaluate_prediction(
            prediction,
            gold,
            diarization_frame_sec=0.1,
            diarization_collar_sec=0.0,
        )

        self.assertEqual(result["overlap_wer"], 0.0)
        self.assertEqual(result["overlap_speaker_attributed_wer"], 0.5)
        self.assertEqual(result["overlap_reference_words"], 2)

    def test_non_overlap_words_are_scored_as_a_separate_stratum(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 0.8,
                    "role": "operator",
                    "text": "Salam buyurun",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 1.0,
                    "end": 2.0,
                    "role": "operator",
                    "text": "Sizi eşidirəm",
                    "overlap": True,
                    "unintelligible": False,
                },
                {
                    "start": 1.2,
                    "end": 1.8,
                    "role": "customer",
                    "text": "Alo",
                    "overlap": True,
                    "unintelligible": False,
                },
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.1,
                                "end": 0.3,
                                "role": "operator",
                                "overlap": False,
                            },
                            {
                                "text": "buyurun",
                                "start": 0.3,
                                "end": 0.6,
                                "role": "operator",
                                "overlap": False,
                            },
                            {
                                "text": "Sizi",
                                "start": 1.05,
                                "end": 1.25,
                                "role": "operator",
                                "overlap": True,
                            },
                            {
                                "text": "anlamıram",
                                "start": 1.3,
                                "end": 1.6,
                                "role": "operator",
                                "overlap": True,
                            },
                        ]
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["non_overlap_wer"], 0.0)
        self.assertEqual(result["non_overlap_speaker_attributed_wer"], 0.0)
        self.assertEqual(result["non_overlap_reference_words"], 2)
        self.assertGreater(result["overlap_wer"], 0.0)
        self.assertEqual(
            result["non_overlap_word_errors"],
            {
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "reference_words": 2,
            },
        )

    def test_gold_time_stratum_overrides_prediction_overlap_flag(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.1,
                                "end": 0.4,
                                "role": "operator",
                                "overlap": True,
                            }
                        ]
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["non_overlap_wer"], 0.0)
        self.assertEqual(result["clear_speech_wer"], 0.0)

    def test_clear_speech_excludes_gold_unintelligible_intervals(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 1.2,
                    "end": 2.0,
                    "role": "operator",
                    "text": "ünvan",
                    "overlap": False,
                    "unintelligible": True,
                },
            ],
        }
        prediction = {
            "source_id": gold["source_id"],
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.1,
                                "end": 0.4,
                                "role": "operator",
                            },
                            {
                                "text": "məbləğ",
                                "start": 1.3,
                                "end": 1.7,
                                "role": "operator",
                            },
                        ]
                    }
                ]
            },
        }

        result = evaluate_prediction(prediction, gold)

        self.assertEqual(result["clear_speech_wer"], 0.0)
        self.assertEqual(result["clear_speech_reference_words"], 1)
        self.assertGreater(result["non_overlap_wer"], 0.0)

    def test_perfect_role_diarization_has_zero_der_and_jer(self) -> None:
        gold = {
            "segments": [
                {"start": 0.0, "end": 2.0, "role": "operator", "text": ""},
                {"start": 2.0, "end": 4.0, "role": "customer", "text": ""},
            ]
        }
        prediction = self._prediction(
            [
                {"start": 0.0, "end": 2.0, "speaker": 0},
                {"start": 2.0, "end": 4.0, "speaker": 1},
            ],
            {0: "operator", 1: "customer"},
        )
        result = evaluate_diarization(
            prediction, gold, frame_sec=0.5, collar_sec=0.0
        )
        self.assertEqual(result["diarization_error_rate"], 0.0)
        self.assertEqual(result["speaker_jaccard_error_rate"], 0.0)
        self.assertEqual(result["speaker_confusion_rate"], 0.0)

    def test_swapped_roles_are_counted_as_speaker_confusion(self) -> None:
        gold = {
            "segments": [
                {"start": 0.0, "end": 2.0, "role": "operator", "text": ""},
                {"start": 2.0, "end": 4.0, "role": "customer", "text": ""},
            ]
        }
        prediction = self._prediction(
            [
                {"start": 0.0, "end": 2.0, "speaker": 0},
                {"start": 2.0, "end": 4.0, "speaker": 1},
            ],
            {0: "customer", 1: "operator"},
        )
        result = evaluate_diarization(
            prediction, gold, frame_sec=0.5, collar_sec=0.0
        )
        self.assertEqual(result["diarization_error_rate"], 1.0)
        self.assertEqual(result["speaker_confusion_rate"], 1.0)
        self.assertEqual(result["missed_speech_rate"], 0.0)
        self.assertEqual(result["false_alarm_rate"], 0.0)

    def test_missed_speech_and_overlap_recall_are_separate(self) -> None:
        gold = {
            "segments": [
                {"start": 0.0, "end": 2.0, "role": "operator", "text": ""},
                {"start": 1.0, "end": 3.0, "role": "customer", "text": ""},
            ]
        }
        prediction = self._prediction(
            [{"start": 0.0, "end": 2.0, "speaker": 0}],
            {0: "operator"},
        )
        result = evaluate_diarization(
            prediction, gold, frame_sec=0.5, collar_sec=0.0
        )
        self.assertEqual(result["missed_speech_rate"], 0.5)
        self.assertEqual(result["false_alarm_rate"], 0.0)
        self.assertEqual(result["overlap_recall"], 0.0)

    def test_coarse_role_split_timing_is_excluded_from_temporal_metrics(self) -> None:
        gold = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "operator",
                    "text": "Bəli",
                    "overlap": True,
                    "timing_precision": "coarse_source_interval",
                },
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": "Məbləği ödədim",
                    "overlap": True,
                    "timing_precision": "coarse_source_interval",
                },
                {
                    "start": 2.0,
                    "end": 4.0,
                    "role": "customer",
                    "text": "Sağ olun",
                    "overlap": False,
                },
            ]
        }
        prediction = self._prediction(
            [{"start": 2.0, "end": 4.0, "speaker": 0}], {0: "customer"}
        )

        result = evaluate_diarization(
            prediction, gold, frame_sec=0.5, collar_sec=0.0
        )

        self.assertEqual(result["diarization_error_rate"], 0.0)
        self.assertIsNone(result["overlap_recall"])
        self.assertEqual(result["coarse_timing_excluded_sec"], 2.0)

    def test_boundary_collar_reduces_timestamp_jitter_penalty(self) -> None:
        gold = {
            "segments": [
                {"start": 0.0, "end": 1.0, "role": "operator", "text": ""}
            ]
        }
        prediction = self._prediction(
            [{"start": 0.2, "end": 1.2, "speaker": 0}], {0: "operator"}
        )
        without_collar = evaluate_diarization(
            prediction, gold, frame_sec=0.1, collar_sec=0.0
        )
        with_collar = evaluate_diarization(
            prediction, gold, frame_sec=0.1, collar_sec=0.25
        )
        self.assertLess(
            with_collar["diarization_error_rate"],
            without_collar["diarization_error_rate"],
        )

    def test_invalid_diarization_grid_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_diarization({}, {}, frame_sec=0.0)

    def test_diarization_rates_are_undefined_without_reference_speech(self) -> None:
        prediction = self._prediction(
            [{"start": 0.0, "end": 2.0, "speaker": 0}], {0: "operator"}
        )

        result = evaluate_diarization(
            prediction, {"segments": []}, frame_sec=0.5, collar_sec=0.0
        )

        self.assertIsNone(result["diarization_error_rate"])
        self.assertIsNone(result["non_overlap_diarization_error_rate"])
        self.assertIsNone(result["false_alarm_rate"])

    def test_gold_schema_rejects_inconsistent_overlap_flag(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "operator",
                    "text": "Salam",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 1.0,
                    "end": 2.5,
                    "role": "customer",
                    "text": "Buyurun",
                    "overlap": False,
                    "unintelligible": False,
                },
            ],
        }
        with self.assertRaisesRegex(ValueError, "overlap flag"):
            validate_gold(gold)

    def test_prediction_and_gold_source_must_match(self) -> None:
        gold = {
            "schema_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "segments": [],
        }
        with self.assertRaisesRegex(ValueError, "source_id"):
            evaluate_prediction({"source_id": "fedcba9876543210"}, gold)

    def test_only_adjudicated_v2_gold_is_production_eligible(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "second_annotator": "reviewer-b",
            "adjudicator": "reviewer-c",
            "review_status": "adjudicated",
            "annotation_provenance": {
                "workflow": "double_blind_text_and_role_v2",
                "independent_drafts": True,
                "presegmented_timestamps": True,
                "model_candidates_revealed": False,
            },
            "segments": [],
        }
        result = evaluate_prediction({"source_id": "0123456789abcdef"}, gold)
        self.assertEqual(result["evaluation_status"], "production_eligible")
        self.assertEqual(result["gold_review_status"], "adjudicated")

    def test_adjudicated_gold_without_blind_provenance_is_provisional(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 2,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "second_annotator": "reviewer-b",
            "adjudicator": "reviewer-c",
            "review_status": "adjudicated",
            "segments": [],
        }

        result = evaluate_prediction({"source_id": gold["source_id"]}, gold)

        self.assertEqual(result["evaluation_status"], "provisional")

    def test_adjudicated_gold_requires_distinct_reviewers(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 1,
            "source_id": "0123456789abcdef",
            "annotator": "reviewer-a",
            "second_annotator": "reviewer-a",
            "adjudicator": "reviewer-c",
            "review_status": "adjudicated",
            "segments": [],
        }
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_gold(gold)

    def test_production_aggregate_rejects_provisional_calls(self) -> None:
        provisional = {
            "evaluation_status": "provisional",
            "wer": 0.2,
            "cer": 0.1,
            "speaker_attributed_wer": 0.3,
            "numeric_entity_error_rate": 0.0,
            "word_errors": {"reference_words": 10},
            "diarization": {
                "diarization_error_rate": 0.1,
                "non_overlap_diarization_error_rate": 0.05,
                "speaker_jaccard_error_rate": 0.08,
                "overlap_recall": None,
                "scored_speech_sec": 4.0,
            },
        }
        with self.assertRaisesRegex(ValueError, "adjudicated"):
            aggregate_evaluations([provisional])
        result = aggregate_evaluations(
            [provisional], require_production_eligible=False
        )
        self.assertEqual(result["evaluation_status"], "provisional")

    def test_aggregate_reports_median_and_nearest_rank_p90(self) -> None:
        evaluations = []
        for value in (0.1, 0.2, 0.8):
            evaluations.append(
                {
                    "evaluation_status": "production_eligible",
                    "wer": value,
                    "cer": value / 2,
                    "speaker_attributed_wer": value,
                    "numeric_entity_error_rate": 0.0,
                    "word_errors": {
                        "substitutions": int(value * 10),
                        "deletions": 0,
                        "insertions": 0,
                        "reference_words": 10,
                    },
                    "speaker_attributed_word_errors": {
                        "substitutions": int(value * 10),
                        "deletions": 0,
                        "insertions": 0,
                        "reference_words": 10,
                    },
                    "numeric_entity_errors": {
                        "substitutions": 0,
                        "deletions": 0,
                        "insertions": 0,
                        "reference_entities": 1,
                    },
                    "diarization": {
                        "diarization_error_rate": value,
                        "non_overlap_diarization_error_rate": value,
                        "speaker_jaccard_error_rate": value,
                        "overlap_recall": 1.0 - value,
                        "scored_speech_sec": 5.0,
                    },
                }
            )
        result = aggregate_evaluations(evaluations)
        self.assertEqual(result["metrics"]["wer"]["median"], 0.2)
        self.assertEqual(result["metrics"]["wer"]["p90"], 0.8)
        self.assertEqual(result["total_reference_words"], 30)
        self.assertEqual(result["word_error_totals"]["errors"], 11)
        self.assertEqual(result["micro_wer"], 0.3667)
        self.assertEqual(result["micro_word_accuracy"], 0.6333)
        self.assertEqual(result["micro_numeric_entity_accuracy"], 1.0)
        self.assertEqual(result["total_scored_speech_sec"], 15.0)


if __name__ == "__main__":
    unittest.main()
