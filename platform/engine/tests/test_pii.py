from __future__ import annotations

import unittest

from azcall.pii import public_redacted_result, redact_text


class PiiTests(unittest.TestCase):
    def test_redacts_azerbaijani_phone_card_iban_and_email(self) -> None:
        text = (
            "Telefon +994 55 123 45 67, kart 4169 7412 3456 7890, "
            "IBAN AZ21 NABZ 0000 0000 1370 1000 1944, email test@example.az"
        )
        result = redact_text(text)
        self.assertNotIn("123 45 67", result.text)
        self.assertNotIn("4169", result.text)
        self.assertNotIn("NABZ", result.text)
        self.assertNotIn("example.az", result.text)
        self.assertEqual(result.entity_counts["phone"], 1)
        self.assertEqual(result.entity_counts["payment_card"], 1)
        self.assertEqual(result.entity_counts["iban"], 1)
        self.assertEqual(result.entity_counts["email"], 1)

    def test_public_result_removes_word_tokens_and_operator_name(self) -> None:
        result = {
            "operator_name": "Private Name",
            "transcript": {
                "segments": [
                    {
                        "text": "Nömrəm 055 123 45 67",
                        "words": [
                            {
                                "start": 0.0,
                                "end": 0.2,
                                "text": " Nömrəm",
                                "role": "Private Name",
                            },
                            {
                                "start": 0.2,
                                "end": 0.4,
                                "text": " 055",
                                "role": "Private Name",
                            },
                            {
                                "start": 0.4,
                                "end": 0.6,
                                "text": " 123",
                                "role": "Private Name",
                            },
                            {
                                "start": 0.6,
                                "end": 0.8,
                                "text": " 45",
                                "role": "Private Name",
                            },
                            {
                                "start": 0.8,
                                "end": 1.0,
                                "text": " 67",
                                "role": "Private Name",
                            },
                        ],
                    }
                ]
            },
            "attempts": [],
            "quality": {"findings": []},
        }
        public = public_redacted_result(result)
        self.assertIsNone(public["operator_name"])
        self.assertNotIn("words", public["transcript"]["segments"][0])
        self.assertIn("[PHONE]", public["transcript"]["segments"][0]["text"])
        self.assertEqual(public["transcript"]["dialogue_turns"][0]["role"], "operator")
        self.assertIn("[PHONE]", public["transcript"]["dialogue_turns"][0]["text"])
        self.assertNotIn("Private Name", str(public))


if __name__ == "__main__":
    unittest.main()
