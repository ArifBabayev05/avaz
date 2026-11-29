from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from azcall.ensemble_stt import (
    build_ensemble,
    build_corpus_report,
    build_text_review_regions,
    select_text_candidates,
)


def result(model: str, text: str, source_id: str = "same") -> dict:
    return {
        "source_id": source_id,
        "model": model,
        "transcript": {"text": text},
    }


class EnsembleSttTests(unittest.TestCase):
    def test_includes_healthy_scribe_text_as_independent_acoustic_family(self) -> None:
        role_result = {
            "source_id": "same",
            "model": "scribe_v2",
            "role_identity": {"provider_native_labels_returned": True},
            "capabilities": {"native_roles_returned": True},
            "transcript": {
                "text": "Salam dünya",
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.0,
                                "end": 0.2,
                                "speaker": "agent",
                                "role": "operator",
                            },
                            {
                                "text": "dünya",
                                "start": 0.2,
                                "end": 0.4,
                                "speaker": "agent",
                                "role": "operator",
                            },
                        ]
                    }
                ],
            },
        }
        adjudicated, hybrid = build_ensemble(
            text_results=[
                result("model-a", "Salam dünya"),
                result("model-b", "Salam aləm"),
            ],
            role_result=role_result,
        )
        acoustic = hybrid["selection"]["acoustic_text_candidate"]
        self.assertTrue(acoustic["included"])
        self.assertTrue(acoustic["selected"])
        self.assertEqual(acoustic["family"], "elevenlabs-scribe")
        self.assertIn("scribe_v2", hybrid["selection"]["selected_models"])
        self.assertIn("elevenlabs-scribe", adjudicated["candidate_families"])
        self.assertEqual(
            hybrid["selection"]["strategy_choice"],
            "acoustic_augmented_family_consensus",
        )

    def test_excludes_severe_underrun_and_selects_best_peer_agreement(self) -> None:
        long_text = " ".join(f"söz{index}" for index in range(40))
        close_text = long_text.replace("söz20", "kəlmə20")
        selected, report = select_text_candidates(
            text_results=[
                result("underrun", "salam qısa"),
                result("primary", long_text),
                result("close", close_text),
            ],
            role_result=result("roles", long_text),
        )
        self.assertEqual(report["excluded_models"], ["underrun"])
        self.assertEqual(report["primary_model"], "primary")
        self.assertEqual([item["model"] for item in selected], ["primary", "close"])

    def test_rejects_cross_audio_results(self) -> None:
        with self.assertRaisesRegex(ValueError, "same audio"):
            select_text_candidates(
                text_results=[result("a", "salam", "one"), result("b", "salam", "two")],
                role_result=result("roles", "salam", "one"),
            )

    def test_corpus_report_labels_metrics_as_proxy_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(
                json.dumps(
                    {
                        "source_id": "one",
                        "summary": {
                            "status": "review_required",
                            "word_count": 10,
                            "role_word_counts": {
                                "operator": 4,
                                "customer": 4,
                                "system": 1,
                                "unknown": 1,
                            },
                        },
                        "selection": {
                            "primary_model": "model-a",
                            "selected_models": ["model-a", "model-b"],
                            "excluded_models": [],
                        },
                        "adjudication_summary": {
                            "region_count": 4,
                            "applied_change_count": 1,
                            "unresolved_region_count": 2,
                            "rejected_change_count": 1,
                            "review_region_count": 3,
                        },
                        "alignment": {
                            "sequence_match_ratio": 0.8,
                            "exact_token_ratio": 0.75,
                        },
                    }
                ),
                encoding="utf-8",
            )
            report = build_corpus_report(hybrid_result_paths=[path])
        self.assertEqual(report["known_role_ratio"], 0.9)
        self.assertEqual(report["resolved_disagreement_ratio"], 0.25)
        self.assertIn("requires_adjudicated_human_gold", report["accuracy_status"])

    def test_maps_unresolved_region_to_audio_without_candidate_text(self) -> None:
        adjudicated = {
            "adjudication": {
                "regions": [
                    {
                        "region_id": "R0001",
                        "reference_start": 1,
                        "reference_end": 2,
                        "contains_digits": True,
                        "context_before": "private context",
                        "variants": [
                            {"text": "055 private", "tokens": ["055"]},
                            {"text": "050 private", "tokens": ["050"]},
                        ],
                    }
                ],
                "audit": [
                    {
                        "region_id": "R0001",
                        "status": "unresolved",
                        "reason": "missing_or_null_decision",
                        "primary_variant_index": 0,
                        "selected_variant_index": None,
                    }
                ],
            }
        }
        hybrid = {
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {"text_token_index": 0, "start": 0.0, "end": 0.2},
                            {"text_token_index": 1, "start": 0.25, "end": 0.6},
                            {"text_token_index": 2, "start": 0.7, "end": 0.9},
                        ]
                    }
                ]
            }
        }
        regions = build_text_review_regions(
            adjudicated=adjudicated,
            hybrid=hybrid,
        )
        self.assertEqual(regions[0]["start"], 0.25)
        self.assertEqual(regions[0]["end"], 0.6)
        self.assertEqual(regions[0]["variant_count"], 2)
        self.assertNotIn("private", json.dumps(regions, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
