from __future__ import annotations

import unittest

from azcall.numeric_disagreement_router import (
    numeric_sequence,
    route_numeric_disagreement,
)


def _result(text: str, *, source_id: str = "0123456789abcdef") -> dict:
    return {
        "source_id": source_id,
        "provider": "test",
        "model": "test/model",
        "transcript": {"text": text, "segments": []},
    }


class NumericDisagreementRouterTests(unittest.TestCase):
    def test_extracts_spoken_and_written_numbers(self) -> None:
        self.assertEqual(
            numeric_sequence(_result("on bir manat və 25 qəpik")),
            ["num:1", "num:1", "num:2", "num:5"],
        )

    def test_keeps_baseline_when_numeric_sequences_agree(self) -> None:
        baseline = _result("məbləğ on bir manatdır")
        judge = _result("məbləğ 11 manatdır")

        routed, decision = route_numeric_disagreement(
            baseline=baseline,
            audio_judge=judge,
        )

        self.assertEqual(routed["transcript"]["text"], baseline["transcript"]["text"])
        self.assertEqual(decision["selected"], "baseline")
        self.assertFalse(decision["gold_used"])

    def test_uses_audio_judge_when_numeric_sequences_disagree(self) -> None:
        baseline = _result("məbləğ on bir manatdır")
        judge = _result("məbləğ on iki manatdır")

        routed, decision = route_numeric_disagreement(
            baseline=baseline,
            audio_judge=judge,
        )

        self.assertEqual(routed["transcript"]["text"], judge["transcript"]["text"])
        self.assertEqual(decision["selected"], "audio_judge")
        self.assertFalse(routed["numeric_disagreement_router"]["promotion_allowed"])

    def test_rejects_source_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_id mismatch"):
            route_numeric_disagreement(
                baseline=_result("11 manat"),
                audio_judge=_result("12 manat", source_id="fedcba9876543210"),
            )


if __name__ == "__main__":
    unittest.main()
