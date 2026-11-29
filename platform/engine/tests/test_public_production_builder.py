from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_public_production import build_public_production


class PublicProductionBuilderTests(unittest.TestCase):
    def test_builder_removes_transcript_and_source_identifiers(self) -> None:
        result = {
            "source_id": "private-source",
            "transcript": {
                "segments": [
                    {
                        "text": "private 0551234567",
                        "words": [
                            {"text": "private", "role": "operator"},
                            {"text": "0551234567", "role": "unknown"},
                        ],
                    }
                ]
            },
            "ensemble": {
                "provider_failure_count": 0,
                "selection": {
                    "primary_model": "google/model-a",
                    "selected_models": ["google/model-a", "openai/model-b"],
                    "excluded_models": [],
                },
                "adjudication": {
                    "region_count": 4,
                    "review_region_count": 1,
                    "applied_change_count": 2,
                    "rejected_change_count": 1,
                },
                "alignment": {"sequence_match_ratio": 0.8},
                "role_audit": {"review_segment_count": 1},
            },
        }
        summary = {
            "call_count": 1,
            "calls": [
                {
                    "call_id": "call_01",
                    "source_id": "private-source",
                    "provider_failure_count": 0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            (path / "call_01.json").write_text(
                json.dumps(result), encoding="utf-8"
            )
            public = build_public_production(path)

        rendered = json.dumps(public)
        self.assertEqual(public["schema_version"], 2)
        self.assertEqual(public["summary"]["known_role_ratio"], 0.5)
        self.assertEqual(public["summary"]["resolved_disagreement_ratio"], 0.75)
        self.assertNotIn("private-source", rendered)
        self.assertNotIn("0551234567", rendered)


if __name__ == "__main__":
    unittest.main()
