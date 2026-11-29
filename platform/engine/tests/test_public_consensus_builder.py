from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.build_public_consensus import build_consensus


class PublicConsensusBuilderTests(unittest.TestCase):
    def test_script_supports_documented_direct_invocation(self) -> None:
        engine_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                sys.executable,
                str(engine_root / "scripts" / "build_public_consensus.py"),
                "--help",
            ],
            cwd=engine_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Build a PII-free public summary", completed.stdout)

    def test_aggregate_contains_only_public_metrics(self) -> None:
        benchmark = {
            "calls": [
                {
                    "id": "call_01",
                    "selected_pass": "model_fallback",
                    "selected_model": "large-v3",
                    "selected_quality": {"decision": "accepted", "score": 0.86},
                },
                {
                    "id": "call_02",
                    "selected_pass": "primary",
                    "selected_model": "azerbaijani-whisper-turbo-ct2",
                    "selected_quality": {
                        "decision": "review_required",
                        "score": 0.8,
                    },
                },
            ]
        }
        domain = {
            "call_01": {"quality": {"decision": "accepted"}},
            "call_02": {"quality": {"decision": "accepted"}},
        }
        large = {
            "call_01": {"quality": {"decision": "accepted"}},
            "call_02": {"quality": {"decision": "review_required"}},
        }
        text_report = SimpleNamespace(
            decision="review_required",
            metrics={
                "token_agreement": 0.6,
                "role_token_agreement": 0.5,
                "numeric_exact": False,
            },
        )
        role_report = SimpleNamespace(
            decision="accepted",
            metrics={"agreeing_models": 2},
        )
        with (
            patch(
                "scripts.build_public_consensus.refresh_prediction",
                side_effect=lambda result: result,
            ),
            patch(
                "scripts.build_public_consensus.evaluate_consensus",
                return_value=text_report,
            ),
            patch(
                "scripts.build_public_consensus.evaluate_role_consensus",
                return_value=role_report,
            ),
        ):
            result = build_consensus(benchmark, domain, large)

        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["summary"]["adaptive_selected_accepted"], 1)
        self.assertEqual(result["summary"]["adaptive_quality_floor"], 0.8)
        self.assertEqual(result["summary"]["fallback_calls"], 1)
        self.assertEqual(result["summary"]["selected_domain_calls"], 1)
        self.assertEqual(result["summary"]["selected_large_v3_calls"], 1)
        self.assertNotIn("calls", result)
        self.assertEqual(set(result), {"schema_version", "privacy", "summary"})

    def test_incomplete_model_coverage_is_rejected(self) -> None:
        benchmark = {
            "calls": [
                {
                    "id": "call_01",
                    "selected_pass": "primary",
                    "selected_model": "large-v3",
                    "selected_quality": {"decision": "accepted", "score": 0.9},
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            build_consensus(benchmark, {}, {"call_01": {}})


if __name__ == "__main__":
    unittest.main()
