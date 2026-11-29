from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.review_evaluation import (
    evaluate_review_packet,
    promotion_gate,
    scoped_promotion_gate,
)


def gold(source: str) -> dict:
    return {
        "schema_version": 2,
        "annotation_guideline_version": 1,
        "source_id": source,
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


def prediction(source: str) -> dict:
    return {
        "source_id": source,
        "operator_name": None,
        "role_mapping": {"0": "operator"},
        "diarization": {"turns": [{"start": 0.0, "end": 1.0, "speaker": 0}]},
        "transcript": {
            "segments": [
                {
                    "words": [
                        {
                            "start": 0.0,
                            "end": 0.8,
                            "text": "Salam",
                            "role": "operator",
                        }
                    ]
                }
            ]
        },
    }


class ReviewEvaluationTests(unittest.TestCase):
    def test_incomplete_adjudication_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": ["fast"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "prediction_files": {
                                    "fast": "predictions/fast/call_01.json"
                                },
                            }
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                evaluate_review_packet(root, ["fast"])

    def test_perfect_adjudicated_packet_is_promotion_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "a" * 16
            (root / "predictions" / "fast").mkdir(parents=True)
            (root / "gold" / "adjudicated").mkdir(parents=True)
            (root / "predictions" / "fast" / "call_01.json").write_text(
                json.dumps(prediction(source)), encoding="utf-8"
            )
            (root / "gold" / "adjudicated" / "call_01.json").write_text(
                json.dumps(gold(source)), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": ["fast"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "prediction_files": {
                                    "fast": "predictions/fast/call_01.json"
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result = evaluate_review_packet(root, ["fast"])
            report = result["models"]["fast"]
            self.assertEqual(report["aggregate"]["metrics"]["wer"]["mean"], 0.0)
            self.assertEqual(report["promotion_gate"]["decision"], "promotion_blocked")
            self.assertIn(
                "mean_overlap_recall_at_least_80pct",
                report["promotion_gate"]["failed_checks"],
            )
            self.assertTrue((root / "evaluation" / "fast" / "manifest.json").is_file())

    def test_human_readable_production_label_is_evaluable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "b" * 16
            label = "Production targeted / gold-calibrated ensemble v3"
            prediction_relative = "predictions/production/call_01.json"
            (root / "predictions" / "production").mkdir(parents=True)
            (root / "gold" / "adjudicated").mkdir(parents=True)
            (root / prediction_relative).write_text(
                json.dumps(prediction(source)), encoding="utf-8"
            )
            (root / "gold" / "adjudicated" / "call_01.json").write_text(
                json.dumps(gold(source)), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": [label],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "prediction_files": {label: prediction_relative},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(root, [label])

            self.assertIn(label, result["models"])
            metrics_file = result["models"][label]["metrics_file"]
            self.assertNotIn(" / ", metrics_file)
            self.assertTrue((root / metrics_file).is_file())

    def test_missing_prediction_files_fall_back_to_embedded_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "f" * 16
            label = "transport-safe"
            (root / "gold" / "adjudicated").mkdir(parents=True)
            (root / "gold" / "adjudicated" / "call_01.json").write_text(
                json.dumps(gold(source)), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": [label],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source,
                                "prediction_files": {
                                    label: "predictions/transport-safe/call_01.json"
                                },
                                "candidates": {
                                    label: [
                                        {
                                            "start": 0.0,
                                            "end": 1.0,
                                            "role": "operator",
                                            "text": "Salam",
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(root, [label])

            report = result["models"][label]
            self.assertEqual(
                report["prediction_sources"], {"embedded_candidate_segments": 1}
            )
            self.assertEqual(report["aggregate"]["metrics"]["wer"]["mean"], 0.0)
            self.assertEqual(
                report["aggregate"]["metrics"]["speaker_attributed_wer"]["mean"],
                0.0,
            )
            self.assertIsNone(
                report["aggregate"]["metrics"]["diarization_error_rate"]
            )
            metrics = json.loads(
                (root / report["metrics_file"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                metrics["calls"][0]["metrics"]["diarization"]["evaluation_status"],
                "unavailable",
            )

    def test_single_owner_gold_is_normalized_and_labeled_for_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "c" * 16
            (root / "predictions" / "fast").mkdir(parents=True)
            (root / "gold" / "drafts" / "reviewer-a").mkdir(parents=True)
            (root / "predictions" / "fast" / "call_01.json").write_text(
                json.dumps(prediction(source)), encoding="utf-8"
            )
            owner_gold = gold(source)
            owner_gold.pop("second_annotator")
            owner_gold.pop("adjudicator")
            owner_gold["review_status"] = "draft"
            owner_gold["annotation_provenance"] = {
                "workflow": "blind_text_and_role_v2",
                "presegmented_timestamps": True,
                "model_candidates_revealed": False,
            }
            owner_gold["segments"][0]["text"] = "Operator: Salam\nNote: yoxlanıldı"
            (root / "gold" / "drafts" / "reviewer-a" / "call_01.json").write_text(
                json.dumps(owner_gold), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "targeted": True,
                        "model_names": ["fast"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "prediction_files": {
                                    "fast": "predictions/fast/call_01.json"
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(
                root,
                ["fast"],
                owner_reviewer="reviewer-a",
            )

            report = result["models"]["fast"]
            self.assertEqual(result["gold_standard"], "owner_reviewed_single_annotator")
            self.assertEqual(report["promotion_gate"]["decision"], "diagnostic_only")
            self.assertFalse(report["promotion_gate"]["independent_adjudication"])
            normalized_path = (
                root / "gold" / "owner-reviewed" / "reviewer-a" / "call_01.json"
            )
            self.assertTrue(normalized_path.is_file())
            normalized = json.loads(normalized_path.read_text(encoding="utf-8"))
            self.assertEqual(normalized["segments"][0]["text"], "Salam")
            self.assertEqual(
                normalized["owner_normalization_audit"]["note_count"], 1
            )

    def test_external_prediction_directory_can_be_compared(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "d" * 16
            external = root / "external-run"
            external.mkdir()
            (external / "call_01.json").write_text(
                json.dumps(prediction(source)), encoding="utf-8"
            )
            (root / "gold" / "drafts" / "reviewer-a").mkdir(parents=True)
            owner_gold = gold(source)
            owner_gold.pop("second_annotator")
            owner_gold.pop("adjudicator")
            owner_gold["review_status"] = "draft"
            owner_gold["annotation_provenance"] = {
                "model_candidates_revealed": False
            }
            (root / "gold" / "drafts" / "reviewer-a" / "call_01.json").write_text(
                json.dumps(owner_gold), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": [],
                        "calls": [{"call_id": "call_01", "prediction_files": {}}],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(
                root,
                ["external"],
                owner_reviewer="reviewer-a",
                prediction_sets={"external": external},
            )

            self.assertIn("external", result["models"])
            self.assertEqual(
                result["models"]["external"]["aggregate"]["metrics"]["wer"][
                    "mean"
                ],
                0.0,
            )

    def test_external_text_only_prediction_marks_diarization_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "f" * 16
            external = root / "external-run"
            external.mkdir()
            text_only = prediction(source)
            text_only["evaluation_capabilities"] = {
                "source": "text_only_test",
                "text": True,
                "segment_roles": False,
                "time_alignment": False,
                "diarization": False,
            }
            (external / "call_01.json").write_text(
                json.dumps(text_only), encoding="utf-8"
            )
            (root / "gold" / "drafts" / "reviewer-a").mkdir(parents=True)
            owner_gold = gold(source)
            owner_gold.pop("second_annotator")
            owner_gold.pop("adjudicator")
            owner_gold["review_status"] = "draft"
            owner_gold["annotation_provenance"] = {
                "model_candidates_revealed": False
            }
            (root / "gold" / "drafts" / "reviewer-a" / "call_01.json").write_text(
                json.dumps(owner_gold), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "model_names": [],
                        "calls": [{"call_id": "call_01", "prediction_files": {}}],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(
                root,
                ["external"],
                owner_reviewer="reviewer-a",
                prediction_sets={"external": external},
            )

            report = result["models"]["external"]
            self.assertIsNone(
                report["aggregate"]["metrics"]["diarization_error_rate"]
            )
            metrics = json.loads(
                (root / report["metrics_file"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                metrics["calls"][0]["metrics"]["diarization"]["evaluation_status"],
                "unavailable",
            )

    def test_representative_clipped_packet_uses_holdout_scope(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = "e" * 16
            (root / "predictions" / "fast").mkdir(parents=True)
            (root / "gold" / "drafts" / "reviewer-a").mkdir(parents=True)
            (root / "predictions" / "fast" / "call_01.json").write_text(
                json.dumps(prediction(source)), encoding="utf-8"
            )
            owner_gold = gold(source)
            owner_gold.pop("second_annotator")
            owner_gold.pop("adjudicator")
            owner_gold["review_status"] = "draft"
            owner_gold["annotation_provenance"] = {
                "model_candidates_revealed": False
            }
            (root / "gold" / "drafts" / "reviewer-a" / "call_01.json").write_text(
                json.dumps(owner_gold), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "targeted": True,
                        "representative": True,
                        "model_names": ["fast"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "prediction_files": {
                                    "fast": "predictions/fast/call_01.json"
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_review_packet(
                root,
                ["fast"],
                owner_reviewer="reviewer-a",
            )

            report = result["models"]["fast"]
            self.assertEqual(
                result["evaluation_scope"], "representative_speech_time_holdout"
            )
            self.assertEqual(
                report["evaluation_scope"], "representative_speech_time_holdout"
            )
            self.assertEqual(
                report["promotion_gate"]["decision"], "owner_calibration_only"
            )
            self.assertEqual(report["promotion_gate"]["scope_blockers"], [])

    def test_all_explicit_thresholds_can_pass(self) -> None:
        aggregate = {
            "micro_wer": 0.12,
            "micro_speaker_attributed_wer": 0.18,
            "micro_numeric_entity_error_rate": 0.02,
            "metrics": {
                "wer": {"median": 0.1, "p90": 0.2},
                "speaker_attributed_wer": {"median": 0.15},
                "non_overlap_wer": {"median": 0.1},
                "clear_speech_wer": {"median": 0.08},
                "overlap_wer": {"p90": 0.18},
                "overlap_speaker_attributed_wer": {"p90": 0.19},
                "numeric_entity_error_rate": {"mean": 0.03},
                "non_overlap_diarization_error_rate": {"median": 0.08},
                "overlap_recall": {"mean": 0.9},
            }
        }
        self.assertEqual(promotion_gate(aggregate)["decision"], "promotion_eligible")
        targeted = scoped_promotion_gate(aggregate, targeted=True)
        self.assertEqual(targeted["decision"], "diagnostic_only")
        self.assertEqual(targeted["metric_decision"], "promotion_eligible")
        self.assertEqual(
            targeted["scope_blockers"],
            ["TARGETED_DISAGREEMENT_SAMPLE_NOT_REPRESENTATIVE"],
        )

    def test_promotion_gate_enforces_overall_micro_accuracy(self) -> None:
        aggregate = {
            "micro_wer": 0.16,
            "micro_speaker_attributed_wer": 0.18,
            "micro_numeric_entity_error_rate": 0.02,
            "metrics": {
                "wer": {"median": 0.1, "p90": 0.2},
                "speaker_attributed_wer": {"median": 0.15},
                "non_overlap_wer": {"median": 0.1},
                "clear_speech_wer": {"median": 0.08},
                "overlap_wer": {"p90": 0.18},
                "overlap_speaker_attributed_wer": {"p90": 0.19},
                "numeric_entity_error_rate": {"mean": 0.03},
                "non_overlap_diarization_error_rate": {"median": 0.08},
                "overlap_recall": {"mean": 0.9},
            },
        }

        gate = promotion_gate(aggregate)

        self.assertEqual(gate["decision"], "promotion_blocked")
        self.assertIn(
            "micro_transcript_accuracy_at_least_85pct", gate["failed_checks"]
        )


if __name__ == "__main__":
    unittest.main()
