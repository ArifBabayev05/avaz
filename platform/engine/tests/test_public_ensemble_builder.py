from __future__ import annotations

import unittest

from scripts.build_public_ensemble import build_public_ensemble


class PublicEnsembleBuilderTests(unittest.TestCase):
    def test_builder_keeps_only_pseudonymous_metrics(self) -> None:
        report = {
            "report_type": "adaptive_multi_stt_ensemble_proxy_audit",
            "call_count": 1,
            "word_count": 100,
            "primary_model_counts": {"google/gemini-3.7-flash": 1},
            "excluded_model_counts": {"openai/bad-model": 1},
            "applied_change_count": 2,
            "rejected_change_count": 1,
            "disagreement_region_count": 10,
            "review_region_count": 6,
            "resolved_disagreement_ratio": 0.4,
            "known_role_ratio": 0.97,
            "unknown_role_word_count": 3,
            "system_word_count": 4,
            "median_sequence_match_ratio": 0.8,
            "note": "private 0551234567 transcript text",
            "calls": [
                {
                    "call": "call_01",
                    "source_id": "private-source-hash",
                    "primary_model": "google/gemini-3.7-flash",
                    "selected_models": ["google/gemini-3.7-flash"],
                    "excluded_models": ["openai/bad-model"],
                    "word_count": 100,
                    "applied_change_count": 2,
                    "review_region_count": 6,
                    "known_role_ratio": 0.97,
                    "sequence_match_ratio": 0.8,
                    "text": "private transcript",
                }
            ],
        }
        public = build_public_ensemble(report)
        rendered = str(public)
        self.assertEqual(public["schema_version"], 1)
        self.assertEqual(public["summary"]["excluded_output_count"], 1)
        self.assertEqual(public["calls"][0]["primary_model"], "gemini-3.7-flash")
        self.assertNotIn("source_id", public["calls"][0])
        self.assertNotIn("0551234567", rendered)
        self.assertNotIn("private transcript", rendered)

    def test_incomplete_call_coverage_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "coverage"):
            build_public_ensemble(
                {
                    "report_type": "adaptive_multi_stt_ensemble_proxy_audit",
                    "call_count": 2,
                    "calls": [{"call": "call_01"}],
                }
            )


if __name__ == "__main__":
    unittest.main()
