from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_omniasr_candidate import (
    _cached,
    _enforce_text_only_contract,
    _result,
)


class OmniAsrCandidateRunnerTests(unittest.TestCase):
    def test_completed_empty_transcript_is_cacheable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "call_01.json"
            result = _result(
                task={
                    "call_id": "call_01",
                    "source_id": "a" * 16,
                    "audio_duration_sec": 12.0,
                },
                text="",
                model_card="omniASR_LLM_1B_v2",
                language="aze_Latn",
                elapsed_sec=1.25,
            )
            path.write_text(json.dumps(result), encoding="utf-8")

            self.assertEqual(
                _cached(
                    path,
                    source_id="a" * 16,
                    model_card="omniASR_LLM_1B_v2",
                    language="aze_Latn",
                ),
                result,
            )

    def test_text_only_result_has_no_fabricated_alignment(self) -> None:
        result = _result(
            task={
                "call_id": "call_01",
                "source_id": "a" * 16,
                "audio_duration_sec": 12.0,
            },
            text="Salam",
            model_card="omniASR_LLM_1B_v2",
            language="aze_Latn",
            elapsed_sec=1.25,
        )

        self.assertEqual(result["transcript"]["segments"], [])
        self.assertFalse(result["evaluation_capabilities"]["time_alignment"])
        self.assertFalse(result["evaluation_capabilities"]["diarization"])

    def test_legacy_result_contract_is_migrated_once(self) -> None:
        result = {
            "transcript": {
                "text": "Salam",
                "segments": [{"start": 0.0, "end": 12.0, "text": "Salam"}],
            }
        }

        self.assertTrue(_enforce_text_only_contract(result))
        self.assertEqual(result["transcript"]["segments"], [])
        self.assertFalse(result["evaluation_capabilities"]["time_alignment"])
        self.assertFalse(_enforce_text_only_contract(result))


if __name__ == "__main__":
    unittest.main()
