from __future__ import annotations

import unittest

from azcall.adjudication import build_adjudicated_gold, compare_annotations


def draft(source: str, annotator: str, text: str, role: str = "operator") -> dict:
    return {
        "schema_version": 2,
        "annotation_guideline_version": 2,
        "source_id": source,
        "annotator": annotator,
        "review_status": "draft",
        "annotation_provenance": {
            "workflow": "blind_text_and_role_v2",
            "presegmented_timestamps": True,
            "model_candidates_revealed": False,
        },
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "role": role,
                "text": text,
                "overlap": False,
                "unintelligible": False,
            }
        ],
    }


class AdjudicationTests(unittest.TestCase):
    def test_identical_drafts_are_agreed(self) -> None:
        source = "a" * 16
        report = compare_annotations(
            {"source_id": source},
            draft(source, "reviewer-a", "Salam"),
            draft(source, "reviewer-b", "Salam"),
        )
        self.assertEqual(report.decision, "agreed")
        self.assertEqual(report.disagreement_regions, ())
        self.assertEqual(report.metrics["token_agreement"], 1.0)

    def test_text_role_and_numeric_differences_require_adjudication(self) -> None:
        source = "b" * 16
        report = compare_annotations(
            {"source_id": source},
            draft(source, "reviewer-a", "123 manat", "operator"),
            draft(source, "reviewer-b", "128 manat", "customer"),
        )
        self.assertEqual(report.decision, "adjudication_required")
        self.assertIn("ANNOTATOR_TEXT_DISAGREEMENT", report.reasons)
        self.assertIn("ANNOTATOR_ROLE_DISAGREEMENT", report.reasons)
        self.assertIn("ANNOTATOR_NUMERIC_DISAGREEMENT", report.reasons)
        self.assertEqual(len(report.disagreement_regions), 1)

    def test_adjudicated_gold_requires_independent_third_person(self) -> None:
        source = "c" * 16
        first = draft(source, "reviewer-a", "Salam")
        second = draft(source, "reviewer-b", "Salam")
        with self.assertRaisesRegex(ValueError, "distinct"):
            build_adjudicated_gold(
                {"source_id": source},
                first,
                second,
                adjudicator="reviewer-a",
                segments=first["segments"],
            )
        gold = build_adjudicated_gold(
            {"source_id": source},
            first,
            second,
            adjudicator="reviewer-c",
            segments=first["segments"],
        )
        self.assertEqual(gold["review_status"], "adjudicated")
        self.assertEqual(gold["second_annotator"], "reviewer-b")
        self.assertTrue(gold["annotation_provenance"]["independent_drafts"])
        self.assertFalse(
            gold["annotation_provenance"]["model_candidates_revealed"]
        )

    def test_model_assisted_draft_is_not_production_adjudication(self) -> None:
        source = "a" * 16
        first = draft(source, "reviewer-a", "Salam")
        second = draft(source, "reviewer-b", "Salam")
        second["annotation_provenance"]["model_candidates_revealed"] = True

        with self.assertRaisesRegex(ValueError, "hidden model candidates"):
            build_adjudicated_gold(
                {"source_id": source},
                first,
                second,
                adjudicator="reviewer-c",
                segments=first["segments"],
            )

    def test_mismatched_sources_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_id"):
            compare_annotations(
                {"source_id": "d" * 16},
                draft("d" * 16, "reviewer-a", "Salam"),
                draft("e" * 16, "reviewer-b", "Salam"),
            )

    def test_mismatched_annotation_guidelines_fail_closed(self) -> None:
        source = "f" * 16
        first = draft(source, "reviewer-a", "Salam")
        second = draft(source, "reviewer-b", "Salam")
        second["annotation_guideline_version"] = 1
        with self.assertRaisesRegex(ValueError, "same annotation guideline"):
            compare_annotations({"source_id": source}, first, second)


if __name__ == "__main__":
    unittest.main()
