from __future__ import annotations

import unittest

from azcall.models import Word
from azcall.uncertainty import confidence_regions


class ConfidenceRegionTests(unittest.TestCase):
    def test_groups_nearby_low_confidence_words_without_exposing_text(self) -> None:
        words = [
            Word(0.0, 0.3, " secret-a", 0.92),
            Word(1.0, 1.3, " secret-b", 0.22),
            Word(1.5, 1.8, " secret-c", 0.40, overlap=True),
            Word(7.0, 7.3, " secret-d", 0.30),
        ]
        regions = confidence_regions(words)
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0]["low_confidence_words"], 2)
        self.assertEqual(regions[0]["overlap_words"], 1)
        self.assertNotIn("text", str(regions))
        self.assertNotIn("secret", str(regions))

    def test_enforces_total_repair_budget(self) -> None:
        words = [
            Word(index * 5.0, index * 5.0 + 0.2, f" word-{index}", 0.1)
            for index in range(10)
        ]
        regions = confidence_regions(
            words,
            context_sec=0.5,
            merge_gap_sec=0.1,
            max_total_sec=3.0,
            max_regions=10,
        )
        self.assertLessEqual(sum(float(item["duration_sec"]) for item in regions), 3.0)

    def test_regions_do_not_overlap_or_exceed_audio_duration(self) -> None:
        words = [
            Word(1.0, 1.3, " one", 0.1),
            Word(12.5, 12.8, " two", 0.1),
            Word(13.0, 13.3, " three", 0.1),
        ]
        regions = confidence_regions(
            words,
            context_sec=2.0,
            merge_gap_sec=1.0,
            max_region_sec=12.0,
            max_total_sec=30.0,
            audio_duration_sec=14.0,
        )
        self.assertTrue(all(float(item["end"]) <= 14.0 for item in regions))
        self.assertTrue(
            all(
                float(right["start"]) >= float(left["end"])
                for left, right in zip(regions, regions[1:])
            )
        )


if __name__ == "__main__":
    unittest.main()
