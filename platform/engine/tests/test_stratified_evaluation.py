from __future__ import annotations

import unittest

from azcall.stratified_evaluation import summarize


def metric_call(
    call_id: str,
    *,
    substitutions: int,
    deletions: int,
    insertions: int,
    reference_words: int,
) -> dict:
    return {
        "call_id": call_id,
        "metrics": {
            "word_errors": {
                "substitutions": substitutions,
                "deletions": deletions,
                "insertions": insertions,
                "reference_words": reference_words,
            }
        },
    }


class StratifiedEvaluationTests(unittest.TestCase):
    def test_summarizes_clear_and_difficult_calls_separately(self) -> None:
        report = summarize(
            {
                "model": "candidate",
                "gold_standard": "owner_reviewed_single_annotator",
                "calls": [
                    metric_call(
                        "call_01",
                        substitutions=0,
                        deletions=0,
                        insertions=0,
                        reference_words=10,
                    ),
                    metric_call(
                        "call_02",
                        substitutions=2,
                        deletions=1,
                        insertions=1,
                        reference_words=10,
                    ),
                ],
            },
            {
                "calls": [
                    {
                        "call_id": "call_01",
                        "difficulty_proxy_tier": "clear_high_agreement",
                    },
                    {
                        "call_id": "call_02",
                        "difficulty_proxy_tier": "difficult_low_agreement",
                    },
                ]
            },
        )

        self.assertEqual(report["overall"]["micro_word_accuracy"], 0.8)
        self.assertEqual(
            report["strata"]["clear_high_agreement"]["micro_word_accuracy"],
            1.0,
        )
        self.assertEqual(
            report["strata"]["difficult_low_agreement"]["micro_word_accuracy"],
            0.6,
        )

    def test_rejects_mismatched_call_sets(self) -> None:
        with self.assertRaisesRegex(ValueError, "call sets differ"):
            summarize(
                {
                    "calls": [
                        metric_call(
                            "call_01",
                            substitutions=0,
                            deletions=0,
                            insertions=0,
                            reference_words=1,
                        )
                    ]
                },
                {
                    "calls": [
                        {
                            "call_id": "call_02",
                            "difficulty_proxy_tier": "medium_agreement",
                        }
                    ]
                },
            )


if __name__ == "__main__":
    unittest.main()
