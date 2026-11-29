from __future__ import annotations

import unittest

from scripts.build_public_benchmark import (
    candidate_rank,
    public_model_name,
    public_safe,
)


def quality(decision: str, score: float, low_ratio: float) -> dict:
    return {
        "decision": decision,
        "score": score,
        "critical": [],
        "warnings": [] if decision == "accepted" else ["LOW_WORD_CONFIDENCE"],
        "metrics": {
            "mean_word_probability": 0.8,
            "low_confidence_word_ratio": low_ratio,
            "repetition": {
                "max_count": 1,
                "duplicate_ratio": 0.0,
                "top": [{"text": "private transcript phrase", "count": 2}],
            },
        },
    }


class PublicBenchmarkBuilderTests(unittest.TestCase):
    def test_public_model_name_strips_local_windows_path(self) -> None:
        self.assertEqual(
            public_model_name(r"work\models\azerbaijani-whisper-turbo-ct2"),
            "azerbaijani-whisper-turbo-ct2",
        )

    def test_accepted_candidate_outranks_review_candidate(self) -> None:
        accepted = {"selected_quality": quality("accepted", 0.86, 0.12)}
        review = {"selected_quality": quality("review_required", 0.9, 0.1)}
        self.assertGreater(candidate_rank(accepted), candidate_rank(review))

    def test_public_output_removes_repetition_text(self) -> None:
        selected = quality("accepted", 0.9, 0.05)
        result = {
            "calls": [
                {
                    "duration_sec": 135.50999999999996,
                    "baseline_quality": quality("review_required", 0.56, 0.2),
                    "selected_quality": selected,
                    "attempts": [{"name": "primary", **selected}],
                }
            ]
        }
        public = public_safe(result)
        self.assertEqual(public["calls"][0]["duration_sec"], 135.51)
        blocks = [
            public["calls"][0]["baseline_quality"],
            public["calls"][0]["selected_quality"],
            *public["calls"][0]["attempts"],
        ]
        for block in blocks:
            self.assertEqual(block["metrics"]["repetition"]["top"], [{"count": 2}])


if __name__ == "__main__":
    unittest.main()
