from __future__ import annotations

import unittest

from azcall.owner_gold import normalize_owner_gold


class OwnerGoldTests(unittest.TestCase):
    def test_notes_role_labels_and_overlapping_duplicates_are_normalized(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 2,
            "source_id": "a" * 16,
            "annotator": "reviewer-a",
            "review_status": "draft",
            "annotation_provenance": {
                "workflow": "blind_text_and_role_v2",
                "presegmented_timestamps": True,
                "model_candidates_revealed": False,
            },
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "operator",
                    "text": "Salam Kontakt Çağrı mərkəzidir, Alo",
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 0.5,
                    "end": 1.0,
                    "role": "operator",
                    "text": (
                        "Kontakt Çağrı\n\n"
                        "Note: (Başda overlap yaşanır çünki Müştəri Alo deyir)"
                    ),
                    "overlap": False,
                    "unintelligible": False,
                },
                {
                    "start": 2.0,
                    "end": 3.0,
                    "role": "system",
                    "text": "Müştəri: Buyur buyur\nOperator: Zənginiz daxil",
                    "overlap": True,
                    "unintelligible": False,
                },
                {
                    "start": 2.5,
                    "end": 3.5,
                    "role": "system",
                    "text": "Müştəri: Buyur\nOpeator: Zənginiz daxil olub",
                    "overlap": True,
                    "unintelligible": False,
                },
            ],
        }

        normalized, audit = normalize_owner_gold(gold)

        texts = [segment["text"] for segment in normalized["segments"]]
        roles = [segment["role"] for segment in normalized["segments"]]
        self.assertEqual(audit["note_count"], 1)
        self.assertEqual(audit["note_speech_chunk_count"], 1)
        self.assertGreaterEqual(audit["duplicate_segments_removed"], 2)
        self.assertNotIn("Note", " ".join(texts))
        self.assertIn("Alo", texts)
        self.assertIn("customer", roles)
        self.assertIn("operator", roles)
        operator_opening = next(
            text
            for text, role in zip(texts, roles, strict=True)
            if role == "operator" and text.startswith("Salam")
        )
        self.assertNotIn("Alo", operator_opening)
        self.assertIn("Zənginiz daxil olub", texts)
        self.assertNotIn("Zənginiz daxil", texts)
        coarse_segments = [
            segment
            for segment in normalized["segments"]
            if segment.get("timing_precision") == "coarse_source_interval"
        ]
        self.assertGreaterEqual(len(coarse_segments), 2)
        self.assertGreaterEqual(audit["coarse_timing_source_count"], 1)
        self.assertEqual(audit["coarse_timing_segment_count"], len(coarse_segments))
        self.assertEqual(
            normalized["annotation_provenance"]["workflow"],
            "single_owner_text_and_role_v1",
        )

    def test_inline_ignore_note_removes_robot_segment_from_scoring(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 2,
            "source_id": "b" * 16,
            "annotator": "reviewer-a",
            "review_status": "draft",
            "annotation_provenance": {"model_candidates_revealed": False},
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "system",
                    "text": "Pojalusta podejtive (robot səsdir, ignore et)",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }

        normalized, audit = normalize_owner_gold(gold)

        self.assertEqual(normalized["segments"], [])
        self.assertEqual(audit["ignored_source_segment_count"], 1)
        self.assertEqual(audit["note_count"], 1)

    def test_revealed_candidate_gold_is_allowed_only_for_training(self) -> None:
        gold = {
            "schema_version": 2,
            "annotation_guideline_version": 2,
            "source_id": "c" * 16,
            "annotator": "owner",
            "review_status": "draft",
            "annotation_provenance": {"model_candidates_revealed": True},
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": "operator",
                    "text": "salam",
                    "overlap": False,
                    "unintelligible": False,
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "revealed model candidates"):
            normalize_owner_gold(gold)

        normalized, audit = normalize_owner_gold(
            gold, allow_revealed_for_training=True
        )

        self.assertTrue(normalized["annotation_provenance"]["model_candidates_revealed"])
        self.assertTrue(audit["revealed_candidate_training_only"])


if __name__ == "__main__":
    unittest.main()
