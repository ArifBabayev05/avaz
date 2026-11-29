from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.gold_quality import audit_gold_quality, audit_saved_gold


def gold(*, source_id: str = "a" * 16, revealed: bool = False) -> dict:
    return {
        "schema_version": 2,
        "annotation_guideline_version": 2,
        "source_id": source_id,
        "annotator": "owner",
        "review_status": "draft",
        "annotation_provenance": {
            "workflow": "blind_text_and_role_v2",
            "presegmented_timestamps": True,
            "model_candidates_revealed": revealed,
        },
        "segments": [
            {
                "start": 0.0,
                "end": 3.0,
                "role": "operator",
                "text": "Salam sizə necə kömək edə bilərəm",
                "overlap": False,
                "unintelligible": False,
            },
            {
                "start": 3.1,
                "end": 5.0,
                "role": "customer",
                "text": "Ödənişi yoxlayın zəhmət olmasa",
                "overlap": False,
                "unintelligible": False,
            },
        ],
    }


class GoldQualityTests(unittest.TestCase):
    def test_complete_blind_draft_is_ready_for_review(self) -> None:
        result = audit_gold_quality(gold())

        self.assertEqual(result["issue_count"], 0)
        self.assertTrue(result["ready_for_training_review"])
        self.assertTrue(result["ready_for_blind_evaluation_review"])

    def test_sparse_text_and_cross_role_overlap_duplicate_are_flagged(self) -> None:
        value = gold()
        value["segments"] = [
            {
                "start": 0.0,
                "end": 6.8,
                "role": "operator",
                "text": "Tarixiniz bəli bəli",
                "overlap": True,
                "unintelligible": False,
            },
            {
                "start": 5.8,
                "end": 7.0,
                "role": "customer",
                "text": "Bəli bəli",
                "overlap": True,
                "unintelligible": False,
            },
        ]

        result = audit_gold_quality(value)

        self.assertEqual(
            result["issue_counts"],
            {
                "CROSS_ROLE_OVERLAP_DUPLICATE": 1,
                "SPARSE_LONG_SPEECH_SEGMENT": 1,
            },
        )
        self.assertFalse(result["ready_for_training_review"])

    def test_revealed_candidate_is_training_review_only(self) -> None:
        result = audit_gold_quality(gold(revealed=True))

        self.assertTrue(result["ready_for_training_review"])
        self.assertFalse(result["ready_for_blind_evaluation_review"])

    def test_same_role_overlap_duplicate_is_flagged(self) -> None:
        value = gold()
        value["segments"] = [
            {
                "start": 0.0,
                "end": 3.0,
                "role": "customer",
                "text": "Hə o birilərdə olmadı",
                "overlap": False,
                "unintelligible": False,
            },
            {
                "start": 1.0,
                "end": 2.0,
                "role": "customer",
                "text": "O birilərdə",
                "overlap": False,
                "unintelligible": False,
            },
        ]

        result = audit_gold_quality(value)

        self.assertEqual(
            result["issue_counts"], {"SAME_ROLE_OVERLAP_DUPLICATE": 1}
        )
        self.assertFalse(result["ready_for_training_review"])

    def test_packet_report_tracks_missing_and_review_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary)
            (packet / "gold" / "drafts" / "owner").mkdir(parents=True)
            tasks = {
                "calls": [
                    {"call_id": "call_01", "source_id": "a" * 16},
                    {"call_id": "call_02", "source_id": "b" * 16},
                ]
            }
            (packet / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
            draft = gold()
            draft["segments"] = [draft["segments"][0]]
            draft["segments"][0].update({"end": 8.0, "text": "Salam"})
            (packet / "gold" / "drafts" / "owner" / "call_01.json").write_text(
                json.dumps(draft), encoding="utf-8"
            )

            result = audit_saved_gold(packet, annotator="owner")

        self.assertEqual(result["saved_call_count"], 1)
        self.assertEqual(result["missing_call_ids"], ["call_02"])
        self.assertEqual(
            result["needs_human_quality_review_call_ids"], ["call_01"]
        )
        self.assertFalse(result["production_gold_ready"])

    def test_complete_packet_does_not_report_missing_calls_as_blocker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary)
            gold_root = packet / "gold" / "drafts" / "owner"
            gold_root.mkdir(parents=True)
            tasks = {
                "calls": [
                    {"call_id": "call_01", "source_id": "a" * 16},
                    {"call_id": "call_02", "source_id": "b" * 16},
                ]
            }
            (packet / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
            first = gold(source_id="a" * 16)
            second = gold(source_id="b" * 16)
            (gold_root / "call_01.json").write_text(
                json.dumps(first), encoding="utf-8"
            )
            (gold_root / "call_02.json").write_text(
                json.dumps(second), encoding="utf-8"
            )

            result = audit_saved_gold(packet, annotator="owner")

        self.assertEqual(result["saved_call_count"], 2)
        self.assertEqual(result["missing_call_ids"], [])
        self.assertNotIn(
            "All packet calls are not yet saved",
            result["production_gold_blockers"],
        )

    def test_explicit_owner_confirmation_accepts_heuristic_warning_for_review(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary)
            gold_root = packet / "gold" / "drafts" / "owner"
            confirmation_root = packet / "gold" / "quality-confirmations"
            gold_root.mkdir(parents=True)
            confirmation_root.mkdir(parents=True)
            tasks = {"calls": [{"call_id": "call_01", "source_id": "a" * 16}]}
            (packet / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
            value = gold()
            value["segments"] = [value["segments"][0]]
            value["segments"][0].update({"end": 8.0, "text": "Salam"})
            (gold_root / "call_01.json").write_text(
                json.dumps(value), encoding="utf-8"
            )
            (confirmation_root / "owner.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "annotator": "owner",
                        "confirmed_call_ids": ["call_01"],
                    }
                ),
                encoding="utf-8",
            )

            result = audit_saved_gold(packet, annotator="owner")

        self.assertEqual(result["needs_human_quality_review_call_ids"], [])
        self.assertEqual(result["ready_for_training_review_call_ids"], ["call_01"])
        self.assertEqual(
            result["ready_for_blind_evaluation_review_call_ids"], ["call_01"]
        )
        self.assertEqual(result["quality_warning_confirmed_call_ids"], ["call_01"])


if __name__ == "__main__":
    unittest.main()
