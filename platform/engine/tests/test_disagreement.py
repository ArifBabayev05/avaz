from __future__ import annotations

import unittest

from azcall.disagreement import disagreement_regions


def prediction(source: str, words: list[tuple[float, float, str, str]]) -> dict:
    return {
        "source_id": source,
        "operator_name": "Agent",
        "transcript": {
            "segments": [
                {
                    "words": [
                        {"start": start, "end": end, "text": text, "role": role}
                        for start, end, text, role in words
                    ]
                }
            ]
        },
    }


class DisagreementRegionTests(unittest.TestCase):
    def test_identical_predictions_have_no_regions(self) -> None:
        words = [(0.2, 0.5, "salam", "Agent")]
        self.assertEqual(
            disagreement_regions(
                {"a": prediction("a" * 16, words), "b": prediction("a" * 16, words)},
                audio_duration_sec=2.0,
            ),
            [],
        )

    def test_numeric_disagreement_is_localized_without_text(self) -> None:
        first = prediction(
            "b" * 16,
            [(1.0, 1.3, "məbləğ", "Agent"), (1.4, 1.8, "123", "customer")],
        )
        second = prediction(
            "b" * 16,
            [(1.0, 1.3, "məbləğ", "Agent"), (1.4, 1.8, "128", "customer")],
        )
        regions = disagreement_regions(
            {"primary": first, "secondary": second}, audio_duration_sec=3.0
        )
        self.assertEqual(len(regions), 1)
        self.assertTrue(regions[0]["numeric_disagreement"])
        self.assertNotIn("candidates", regions[0])
        self.assertNotIn("123", str(regions))

    def test_role_disagreement_is_detected_for_equal_text(self) -> None:
        first = prediction("c" * 16, [(0.5, 0.9, "salam", "Agent")])
        second = prediction("c" * 16, [(0.5, 0.9, "salam", "customer")])
        regions = disagreement_regions(
            {"primary": first, "secondary": second}, audio_duration_sec=2.0
        )
        self.assertTrue(regions[0]["role_disagreement"])

    def test_private_mode_includes_candidate_text(self) -> None:
        first = prediction("d" * 16, [(0.5, 0.9, "salam", "Agent")])
        second = prediction("d" * 16, [(0.5, 0.9, "sağol", "Agent")])
        regions = disagreement_regions(
            {"primary": first, "secondary": second},
            audio_duration_sec=2.0,
            include_text=True,
        )
        self.assertEqual(regions[0]["candidates"]["primary"], "salam")

    def test_source_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "same"):
            disagreement_regions(
                {
                    "a": prediction("e" * 16, [(0.0, 0.2, "a", "Agent")]),
                    "b": prediction("f" * 16, [(0.0, 0.2, "b", "Agent")]),
                },
                audio_duration_sec=1.0,
            )


if __name__ == "__main__":
    unittest.main()
