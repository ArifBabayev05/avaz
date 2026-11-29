from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.stt_candidate_audit import audit_candidate_sets, run_candidate_audit


def result(source_id: str, text: str) -> dict:
    return {"source_id": source_id, "text": text}


class SttCandidateAuditTests(unittest.TestCase):
    def test_flags_underrun_and_keeps_accuracy_unclaimed(self) -> None:
        report = audit_candidate_sets(
            {
                "a": {"call_01": result("source", "bir iki üç dörd beş altı")},
                "b": {"call_01": result("source", "bir iki üç dörd beş altı")},
                "short": {"call_01": result("source", "bir")},
            }
        )
        short = report["models"]["short"]
        self.assertEqual(short["finding_counts"], {"TRANSCRIPT_UNDERRUN": 1})
        self.assertEqual(report["proxy_primary_counts"], {})
        self.assertEqual(report["models"]["b"]["duplicate_of"], "a")
        self.assertIn("requires_adjudicated_gold", report["accuracy_status"])
        self.assertNotIn("accuracy", short)

    def test_reports_digit_sequence_disagreement_without_text(self) -> None:
        report = audit_candidate_sets(
            {
                "a": {"call_01": result("source", "məbləğ 35 manat")},
                "b": {"call_01": result("source", "məbləğ 53 manat")},
            }
        )
        self.assertEqual(report["digit_sequences_exact_clip_count"], 0)
        self.assertNotIn("text", str(report["calls"]))
        self.assertNotIn("source", str(report["calls"]))

    def test_exact_duplicate_candidate_does_not_vote_twice(self) -> None:
        report = audit_candidate_sets(
            {
                "a": {"call_01": result("source", "bir iki üç")},
                "a-copy": {"call_01": result("source", "bir iki üç")},
                "b": {"call_01": result("source", "bir iki dörd")},
            }
        )
        self.assertEqual(report["unique_candidate_count"], 2)
        self.assertEqual(report["duplicate_candidate_groups"], [["a", "a-copy"]])
        self.assertEqual(report["models"]["a-copy"]["duplicate_of"], "a")
        self.assertNotIn("a-copy", report["proxy_primary_counts"])

    def test_stratifies_clear_and_difficult_agreement_proxies(self) -> None:
        report = audit_candidate_sets(
            {
                "a": {
                    "call_01": result("source-1", "bir iki üç dörd beş"),
                    "call_02": result("source-2", "bir iki üç"),
                },
                "b": {
                    "call_01": result("source-1", "bir iki üç dörd altı"),
                    "call_02": result("source-2", "dörd beş altı"),
                },
            }
        )
        self.assertEqual(
            report["difficulty_proxy_tier_counts"],
            {"clear_high_agreement": 1, "difficult_low_agreement": 1},
        )
        self.assertEqual(
            report["calls"][0]["difficulty_proxy_tier"],
            "clear_high_agreement",
        )
        self.assertEqual(
            report["calls"][1]["difficulty_proxy_tier"],
            "difficult_low_agreement",
        )

    def test_rejects_mismatched_call_sets_and_sources(self) -> None:
        with self.assertRaisesRegex(ValueError, "call sets"):
            audit_candidate_sets(
                {
                    "a": {"call_01": result("source", "salam")},
                    "b": {"call_02": result("source", "salam")},
                }
            )
        with self.assertRaisesRegex(ValueError, "sources"):
            audit_candidate_sets(
                {
                    "a": {"call_01": result("source-a", "salam")},
                    "b": {"call_01": result("source-b", "salam")},
                }
            )

    def test_run_can_select_calls_from_larger_candidate_directories(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for name in ("left", "right"):
                directory = base / name
                directory.mkdir()
                for index in (1, 2):
                    (directory / f"call_{index:02d}.json").write_text(
                        json.dumps(
                            {
                                "call_id": f"call_{index:02d}",
                                "source_id": f"source-{index}",
                                "text": f"{name} {index}",
                            }
                        ),
                        encoding="utf-8",
                    )
            report = run_candidate_audit(
                {"left": base / "left", "right": base / "right"},
                base / "report.json",
                call_ids={"call_02"},
            )
            self.assertEqual(report["clip_count"], 1)
            self.assertEqual(report["selected_call_ids"], ["call_02"])

    def test_run_rejects_missing_selected_call(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for name in ("left", "right"):
                directory = base / name
                directory.mkdir()
                (directory / "call_01.json").write_text(
                    json.dumps(
                        {
                            "call_id": "call_01",
                            "source_id": "source-1",
                            "text": name,
                        }
                    ),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(ValueError, "missing calls"):
                run_candidate_audit(
                    {"left": base / "left", "right": base / "right"},
                    base / "report.json",
                    call_ids={"call_02"},
                )


if __name__ == "__main__":
    unittest.main()
