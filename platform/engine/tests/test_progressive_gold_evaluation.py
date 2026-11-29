from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.progressive_gold_evaluation import evaluate_progressive_gold


def _gold(source_id: str, role: str, text: str) -> dict:
    return {
        "schema_version": 2,
        "annotation_guideline_version": 2,
        "source_id": source_id,
        "annotator": "owner",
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


def _prediction(source_id: str, role: str, text: str) -> dict:
    return {
        "source_id": source_id,
        "transcript": {
            "text": text,
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "role": role,
                    "speaker": role,
                    "text": text,
                }
            ],
        },
    }


class ProgressiveGoldEvaluationTests(unittest.TestCase):
    def test_same_role_overlap_duplicate_is_counted_once_without_changing_gold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary) / "packet"
            gold_root = packet / "gold" / "drafts" / "owner"
            candidate = Path(temporary) / "candidate"
            gold_root.mkdir(parents=True)
            candidate.mkdir()
            source_id = "a" * 16
            gold = _gold(source_id, "operator", "salam dünya")
            duplicate = dict(gold["segments"][0])
            duplicate.update({"start": 0.2, "end": 0.8})
            gold["segments"].append(duplicate)
            (gold_root / "call_01.json").write_text(
                json.dumps(gold), encoding="utf-8"
            )
            (candidate / "call_01.json").write_text(
                json.dumps(_prediction(source_id, "operator", "salam dünya")),
                encoding="utf-8",
            )
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source_id,
                                "clip_provenance": {
                                    "original_source_id": "source-1"
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            confirmations = packet / "gold" / "quality-confirmations"
            confirmations.mkdir()
            (confirmations / "owner.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "annotator": "owner",
                        "confirmed_call_ids": ["call_01"],
                    }
                ),
                encoding="utf-8",
            )

            result = evaluate_progressive_gold(
                packet=packet,
                candidate_dirs={"candidate": candidate},
            )

            unchanged = json.loads((gold_root / "call_01.json").read_text())

        self.assertEqual(result["models"]["candidate"]["totals"]["text_accuracy"], 1.0)
        self.assertEqual(
            result["owner_gold_normalization"]["duplicate_segments_removed"], 1
        )
        self.assertEqual(len(unchanged["segments"]), 2)

    def test_compares_candidates_on_common_quality_ready_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary) / "packet"
            gold_root = packet / "gold" / "drafts" / "owner"
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            gold_root.mkdir(parents=True)
            first.mkdir()
            second.mkdir()
            calls = []
            for index, (role, text) in enumerate(
                (("operator", "salam"), ("customer", "çox sağ olun")), start=1
            ):
                call_id = f"call_{index:02d}"
                source_id = str(index) * 16
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": f"source-{index}"},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(_gold(source_id, role, text)), encoding="utf-8"
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(
                        _prediction(
                            source_id,
                            role,
                            text if index == 1 else "çox sağ",
                        )
                    ),
                    encoding="utf-8",
                )
                (second / f"{call_id}.json").write_text(
                    json.dumps(_prediction(source_id, role, text)), encoding="utf-8"
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            result = evaluate_progressive_gold(
                packet=packet,
                candidate_dirs={"first": first, "second": second},
            )

        self.assertEqual(result["common_evaluated_call_ids"], ["call_01", "call_02"])
        self.assertTrue(result["candidate_set_complete"])
        self.assertEqual(result["models"]["first"]["totals"]["word_errors"], 1)
        self.assertEqual(result["models"]["first"]["totals"]["text_accuracy"], 0.75)
        self.assertEqual(result["models"]["second"]["totals"]["text_accuracy"], 1.0)
        self.assertIsNone(
            result["models"]["second"]["totals"]["numeric_entity_accuracy"]
        )
        self.assertFalse(result["promotion_allowed"])

    def test_uses_intersection_when_a_candidate_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            packet = Path(temporary) / "packet"
            gold_root = packet / "gold" / "drafts" / "owner"
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            gold_root.mkdir(parents=True)
            first.mkdir()
            second.mkdir()
            calls = []
            for index in (1, 2):
                call_id = f"call_{index:02d}"
                source_id = str(index) * 16
                calls.append({"call_id": call_id, "source_id": source_id})
                gold = _gold(source_id, "operator", "salam")
                prediction = _prediction(source_id, "operator", "salam")
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(gold), encoding="utf-8"
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(prediction), encoding="utf-8"
                )
                if index == 1:
                    (second / f"{call_id}.json").write_text(
                        json.dumps(prediction), encoding="utf-8"
                    )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            result = evaluate_progressive_gold(
                packet=packet,
                candidate_dirs={"first": first, "second": second},
            )

        self.assertEqual(result["common_evaluated_call_ids"], ["call_01"])
        self.assertEqual(result["missing_by_candidate"]["second"], ["call_02"])
        self.assertFalse(result["candidate_set_complete"])


if __name__ == "__main__":
    unittest.main()
