from __future__ import annotations

import unittest

from azcall.consensus import evaluate_consensus, evaluate_role_consensus


def prediction(source_id: str, words: list[tuple[str, str]], decision: str = "accepted") -> dict:
    return {
        "source_id": source_id,
        "operator_name": "Operator",
        "quality": {"decision": decision},
        "transcript": {
            "segments": [
                {
                    "words": [
                        {
                            "start": index * 0.2,
                            "end": index * 0.2 + 0.15,
                            "text": text,
                            "role": role,
                        }
                        for index, (text, role) in enumerate(words)
                    ]
                }
            ]
        },
    }


def role_prediction(
    source_id: str,
    mapping: dict[str, str],
    confidence: float,
) -> dict:
    return {
        "source_id": source_id,
        "role_mapping": mapping,
        "role_confidence": confidence,
    }


class ConsensusTests(unittest.TestCase):
    def test_identical_accepted_results_pass(self) -> None:
        words = [("salam", "operator"), ("123", "customer")]
        report = evaluate_consensus(prediction("a" * 16, words), prediction("a" * 16, words))
        self.assertEqual(report.decision, "accepted")
        self.assertEqual(report.reasons, ())

    def test_numeric_disagreement_forces_review(self) -> None:
        first = prediction("b" * 16, [("məbləğ", "operator"), ("123", "customer")])
        second = prediction("b" * 16, [("məbləğ", "operator"), ("128", "customer")])
        report = evaluate_consensus(first, second)
        self.assertEqual(report.decision, "review_required")
        self.assertIn("NUMERIC_DISAGREEMENT", report.reasons)
        self.assertNotIn("123", str(report.to_dict()))

    def test_upstream_review_is_preserved(self) -> None:
        words = [("salam", "operator")]
        report = evaluate_consensus(
            prediction("c" * 16, words, "review_required"),
            prediction("c" * 16, words),
        )
        self.assertIn("PRIMARY_NOT_ACCEPTED", report.reasons)

    def test_mismatched_sources_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "same"):
            evaluate_consensus(
                prediction("d" * 16, [("salam", "operator")]),
                prediction("e" * 16, [("salam", "operator")]),
            )

    def test_role_consensus_uses_confident_majority(self) -> None:
        source = "f" * 16
        majority = {"0": "operator", "1": "customer"}
        minority = {"0": "customer", "1": "operator"}
        report = evaluate_role_consensus(
            {
                "fast": role_prediction(source, majority, 0.9),
                "large": role_prediction(source, majority, 0.8),
                "domain": role_prediction(source, minority, 0.95),
            }
        )
        self.assertEqual(report.decision, "accepted")
        self.assertEqual(report.selected_role_mapping, majority)
        self.assertEqual(report.metrics["agreeing_models"], 2)

    def test_role_consensus_preserves_low_confidence_review(self) -> None:
        source = "1" * 16
        mapping = {"0": "operator", "1": "customer"}
        report = evaluate_role_consensus(
            {
                "fast": role_prediction(source, mapping, 0.25),
                "large": role_prediction(source, mapping, 0.3),
                "domain": role_prediction(source, mapping, 0.2),
            }
        )
        self.assertEqual(report.decision, "review_required")
        self.assertIn("LOW_ROLE_CONFIDENCE", report.reasons)

    def test_two_model_role_tie_fails_closed(self) -> None:
        source = "2" * 16
        report = evaluate_role_consensus(
            {
                "a": role_prediction(
                    source, {"0": "operator", "1": "customer"}, 1.0
                ),
                "b": role_prediction(
                    source, {"0": "customer", "1": "operator"}, 1.0
                ),
            }
        )
        self.assertIn("ROLE_MAPPING_TIE", report.reasons)


if __name__ == "__main__":
    unittest.main()
