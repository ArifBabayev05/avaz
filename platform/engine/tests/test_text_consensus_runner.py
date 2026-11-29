from __future__ import annotations

import unittest

from scripts.build_text_consensus_packet import _text


class TextConsensusRunnerTests(unittest.TestCase):
    def test_role_aware_segments_take_priority_over_raw_json_response(self) -> None:
        result = {
            "text": '{"segments":[{"role":"operator","text":"Salam"}]}',
            "transcript": {
                "segments": [
                    {"role": "operator", "text": "Salam"},
                    {"role": "customer", "text": "Buyurun"},
                ]
            },
        }

        self.assertEqual(_text(result), "Salam Buyurun")

    def test_plain_text_result_remains_supported(self) -> None:
        self.assertEqual(_text({"text": "Salam"}), "Salam")


if __name__ == "__main__":
    unittest.main()
