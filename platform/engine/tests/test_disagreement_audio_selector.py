from __future__ import annotations

import json
import unittest

from azcall.disagreement_audio_selector import (
    apply_decisions,
    build_disagreements,
    parse_decisions,
)
from azcall.evaluation import prediction_tokens


def _result(text: str, *, words: list[dict] | None = None) -> dict:
    return {
        "source_id": "source-a",
        "transcript": {
            "text": text,
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "role": "customer",
                    "text": text,
                    "words": words or [],
                }
            ],
        },
    }


class DisagreementAudioSelectorTests(unittest.TestCase):
    def test_builds_bounded_timed_choices(self) -> None:
        anchor = _result("salam dünya indi")
        candidate = _result("salam dunya indi")
        timing = _result(
            "salam dünya indi",
            words=[
                {"text": "salam", "start": 0.1, "end": 0.4},
                {"text": "dünya", "start": 0.5, "end": 0.9},
                {"text": "indi", "start": 1.0, "end": 1.3},
            ],
        )

        rows = build_disagreements(
            anchor_result=anchor,
            candidate_results=[candidate],
            timing_result=timing,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].anchor_position, 1)
        self.assertEqual([choice.text for choice in rows[0].choices], ["dünya", "dunya"])
        self.assertEqual((rows[0].start_sec, rows[0].end_sec), (0.15, 1.25))

    def test_invalid_or_missing_decisions_fail_closed_to_anchor(self) -> None:
        rows = build_disagreements(
            anchor_result=_result("salam dünya indi"),
            candidate_results=[_result("salam dunya indi")],
            timing_result=_result("salam dünya indi"),
        )

        decisions = parse_decisions(
            json.dumps(
                {"decisions": [{"id": "d001", "choice": "Z", "confidence": "high"}]}
            ),
            rows,
        )

        self.assertEqual(decisions, [{"id": "d001", "choice": "A", "confidence": "low"}])

    def test_applies_only_accepted_nonterminal_nonnumeric_choice(self) -> None:
        anchor = _result("salam dünya indi")
        evidence = {
            "model": "test",
            "disagreements_digest": "digest",
            "disagreements": [
                {
                    "disagreement_id": "d001",
                    "anchor_position": 1,
                    "choices": [
                        {"label": "A", "text": "dünya", "current": True},
                        {"label": "B", "text": "dunya", "current": False},
                    ],
                }
            ],
            "decisions": [{"id": "d001", "choice": "B", "confidence": "high"}],
        }

        selected = apply_decisions(anchor_result=anchor, evidence=evidence)

        self.assertEqual(prediction_tokens(selected), ["salam", "dunya", "indi"])
        self.assertEqual(
            selected["audio_disagreement_selector"]["accepted_change_count"], 1
        )


if __name__ == "__main__":
    unittest.main()
