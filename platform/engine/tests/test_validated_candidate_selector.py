from __future__ import annotations

import copy
import unittest

from azcall.evaluation import prediction_tokens
from azcall.validated_candidate_selector import (
    CASCADE_CANDIDATE_NAMES,
    CANDIDATE_NAMES,
    select_semantic_cascade,
    select_validated_candidate,
)


def _result(text: str, *, source_id: str = "source-a") -> dict:
    words = []
    cursor = 0.0
    for index, token in enumerate(text.split()):
        words.append(
            {
                "text": token,
                "normalized": token.casefold(),
                "start": cursor,
                "end": cursor + 0.1,
                "speaker": "speaker_1",
                "role": "customer",
                "text_token_index": index,
            }
        )
        cursor += 0.1
    return {
        "source_id": source_id,
        "diarization": {"strategy": "kept"},
        "transcript": {
            "text": text,
            "segments": [
                {
                    "start": 0.0,
                    "end": cursor,
                    "text": text,
                    "speaker": "speaker_1",
                    "role": "customer",
                    "words": words,
                }
            ],
        },
    }


class ValidatedCandidateSelectorTests(unittest.TestCase):
    def test_applies_strong_consensus_without_rebuilding_roles_or_numbers(self) -> None:
        anchor = _result("ünvan deyil 26")
        alternative = _result("ünvan yadımdadır 26")
        candidates = {
            name: copy.deepcopy(
                alternative if name in {"c1", "c10", "c11", "c4", "gemini35"} else anchor
            )
            for name in CANDIDATE_NAMES
        }

        selected, evidence = select_validated_candidate(
            anchor_result=anchor, candidates=candidates
        )

        self.assertEqual(selected["transcript"]["text"], "ünvan yadımdadır 26")
        self.assertEqual(selected["diarization"], {"strategy": "kept"})
        self.assertEqual(
            selected["transcript"]["segments"][0]["words"][1]["role"],
            "customer",
        )
        self.assertEqual(evidence["status"], "selected")
        self.assertEqual(evidence["changed_token_count"], 1)
        self.assertEqual(prediction_tokens(selected)[-2:], ["num:2", "num:6"])

    def test_protects_short_anchor_token_from_deletion(self) -> None:
        anchor = _result("ad soyad a adı")
        omitted = _result("ad soyad adı")
        candidates = {name: copy.deepcopy(omitted) for name in CANDIDATE_NAMES}

        selected, evidence = select_validated_candidate(
            anchor_result=anchor, candidates=candidates
        )

        self.assertEqual(selected["transcript"]["text"], "ad soyad a adı")
        self.assertEqual(evidence["status"], "anchor_retained")

    def test_requires_three_candidates_before_deleting_a_word(self) -> None:
        anchor = _result("bu həftə hazırdır")
        omitted = _result("bu hazırdır")
        two_supporters = {
            name: copy.deepcopy(
                omitted if name in {"c1", "level"} else anchor
            )
            for name in CANDIDATE_NAMES
        }
        blocked, blocked_evidence = select_validated_candidate(
            anchor_result=anchor,
            candidates=two_supporters,
        )

        three_supporters = copy.deepcopy(two_supporters)
        three_supporters["c4"] = copy.deepcopy(omitted)
        selected, selected_evidence = select_validated_candidate(
            anchor_result=anchor,
            candidates=three_supporters,
        )

        self.assertEqual(blocked["transcript"]["text"], "bu həftə hazırdır")
        self.assertEqual(blocked_evidence["status"], "anchor_retained")
        self.assertEqual(selected["transcript"]["text"], "bu hazırdır")
        self.assertEqual(selected_evidence["status"], "selected")
        self.assertEqual(selected_evidence["minimum_deletion_support"], 3)

    def test_rejects_source_mismatch(self) -> None:
        anchor = _result("salam")
        candidates = {name: _result("salam") for name in CANDIDATE_NAMES}
        candidates["c4"] = _result("salam", source_id="source-b")

        with self.assertRaisesRegex(ValueError, "source_id"):
            select_validated_candidate(anchor_result=anchor, candidates=candidates)

    def test_semantic_cascade_applies_supported_non_trivial_edit(self) -> None:
        anchor = _result("köhnə düzgün söz")
        alternative = _result("tamamilə düzgün söz")
        candidates = {
            name: copy.deepcopy(
                alternative if name in {"c11", "c4", "level"} else anchor
            )
            for name in CASCADE_CANDIDATE_NAMES
        }

        selected, evidence = select_semantic_cascade(
            anchor_result=anchor,
            validated_result=anchor,
            candidates=candidates,
        )

        self.assertEqual(selected["transcript"]["text"], "tamamilə düzgün söz")
        self.assertEqual(evidence["status"], "selected")
        self.assertEqual(evidence["changed_token_count"], 1)
        self.assertEqual(evidence["language_weight"], 0.0)

    def test_semantic_cascade_protects_negation_spelling_and_terminal_word(self) -> None:
        anchor = _result("olmayıb ondan son")
        alternative = _result("onlar tam")
        candidates = {
            name: copy.deepcopy(
                alternative if name in {"c11", "c4", "level"} else anchor
            )
            for name in CASCADE_CANDIDATE_NAMES
        }

        selected, evidence = select_semantic_cascade(
            anchor_result=anchor,
            validated_result=anchor,
            candidates=candidates,
        )

        self.assertEqual(selected["transcript"]["text"], "olmayıb ondan son")
        self.assertEqual(evidence["status"], "anchor_retained")

    def test_semantic_cascade_rejects_source_mismatch(self) -> None:
        anchor = _result("salam")
        candidates = {
            name: _result("salam") for name in CASCADE_CANDIDATE_NAMES
        }
        candidates["diarized"] = _result("salam", source_id="source-b")

        with self.assertRaisesRegex(ValueError, "source_id"):
            select_semantic_cascade(
                anchor_result=anchor,
                validated_result=anchor,
                candidates=candidates,
            )


if __name__ == "__main__":
    unittest.main()
