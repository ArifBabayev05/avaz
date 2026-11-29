from __future__ import annotations

import unittest

from azcall.localdoc_training_data import evenly_spaced_offsets, source_group_id


class LocalDocTrainingDataTests(unittest.TestCase):
    def test_offsets_cover_both_ends_without_overlap(self) -> None:
        self.assertEqual(
            evenly_spaced_offsets(
                dataset_size=100,
                bucket_count=4,
                rows_per_bucket=10,
            ),
            [0, 30, 60, 90],
        )

    def test_single_bucket_uses_middle(self) -> None:
        self.assertEqual(
            evenly_spaced_offsets(
                dataset_size=100,
                bucket_count=1,
                rows_per_bucket=10,
            ),
            [45],
        )

    def test_invalid_or_overlapping_config_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            evenly_spaced_offsets(
                dataset_size=100,
                bucket_count=0,
                rows_per_bucket=10,
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evenly_spaced_offsets(
                dataset_size=10,
                bucket_count=10,
                rows_per_bucket=9,
            )

    def test_source_group_uses_only_final_numeric_suffix(self) -> None:
        self.assertEqual(
            source_group_id("12345_67.wav"),
            "localdoc-source-12345",
        )
        self.assertEqual(
            source_group_id("book.2-az_9.wav"),
            "localdoc-source-book.2-az",
        )
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            source_group_id("../../unsafe.wav")


if __name__ == "__main__":
    unittest.main()
