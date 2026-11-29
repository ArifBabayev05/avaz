from __future__ import annotations

import unittest

from azcall.preprocessed_role_evaluation import (
    RoleTransferGateConfig,
    role_transfer_gate,
)


def _baseline(*, confidence: float) -> dict:
    return {
        "source_id": "same",
        "role_confidence": confidence,
        "transcript": {
            "segments": [
                {
                    "words": [
                        {"text": "Salam", "role": "customer"},
                        {"text": "buyurun", "role": "customer"},
                    ]
                }
            ]
        },
    }


def _mapped() -> dict:
    return {
        "source_id": "same",
        "transcript": {
            "segments": [
                {
                    "words": [
                        {"text": "Salam", "role": "operator"},
                        {"text": "buyurun", "role": "operator"},
                    ]
                }
            ]
        },
        "speaker_role_transfer": {
            "speaker_mapping": {"0": "operator", "1": "customer"},
            "accepted_alignment_pairs": 2,
            "exact_alignment_pairs": 2,
            "speaker_role_scores": {
                "0": {"operator": 2.0},
                "1": {"customer": 2.0},
            },
        },
    }


class PreprocessedRoleEvaluationTests(unittest.TestCase):
    def test_gate_accepts_uncertain_high_alignment_role_change(self) -> None:
        result = role_transfer_gate(baseline=_baseline(confidence=0.75), mapped=_mapped())

        self.assertEqual(result["decision"], "accepted")
        self.assertEqual(result["metrics"]["role_changed_word_count"], 2)

    def test_gate_rejects_already_confident_baseline(self) -> None:
        result = role_transfer_gate(baseline=_baseline(confidence=1.0), mapped=_mapped())

        self.assertEqual(result["decision"], "rejected")
        self.assertIn("ORIGINAL_ROLE_CONFIDENCE_ALREADY_HIGH", result["reasons"])

    def test_gate_fails_closed_on_weak_mapping_margin(self) -> None:
        mapped = _mapped()
        mapped["speaker_role_transfer"]["speaker_role_scores"] = {
            "0": {"operator": 1.0, "customer": 0.9},
            "1": {"operator": 0.9, "customer": 1.0},
        }

        result = role_transfer_gate(
            baseline=_baseline(confidence=0.75),
            mapped=mapped,
            config=RoleTransferGateConfig(min_mapping_margin=0.8),
        )

        self.assertEqual(result["decision"], "rejected")
        self.assertIn("ROLE_MAPPING_MARGIN_TOO_LOW", result["reasons"])


if __name__ == "__main__":
    unittest.main()
