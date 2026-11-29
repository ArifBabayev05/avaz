from __future__ import annotations

import unittest

from azcall.role_sequence_transfer import transfer_role_sequence


def _result(source: str, segments: list[tuple[str, str]]) -> dict:
    return {
        "source_id": source,
        "model": "test/model",
        "audio": {"duration_sec": 2.0},
        "transcript": {
            "text": " ".join(text for _role, text in segments),
            "segments": [
                {"role": role, "text": text} for role, text in segments
            ],
        },
    }


class RoleSequenceTransferTests(unittest.TestCase):
    def test_transfers_roles_while_preserving_better_text(self) -> None:
        source = "a" * 16
        text = _result(source, [("operator", "salam"), ("operator", "çox sağ olun")])
        roles = _result(source, [("operator", "salam"), ("customer", "çox sağol")])

        result = transfer_role_sequence(text_result=text, role_result=roles)

        self.assertEqual(result["transcript"]["text"], "salam çox sağ olun")
        self.assertEqual(
            [segment["role"] for segment in result["transcript"]["segments"]],
            ["operator", "customer"],
        )
        self.assertFalse(result["role_sequence_transfer"]["promotion_allowed"])

    def test_rejects_source_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "different audio"):
            transfer_role_sequence(
                text_result=_result("a" * 16, [("operator", "salam")]),
                role_result=_result("b" * 16, [("operator", "salam")]),
            )


if __name__ == "__main__":
    unittest.main()
