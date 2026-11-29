from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from azcall.context_stitch import ContextClip, contiguous_runs, stitch_pcm_wav


def _write_wav(path: Path, samples: list[int], sample_rate: int = 10) -> None:
    data = b"".join(int(sample).to_bytes(2, "little", signed=True) for sample in samples)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(data)


class ContextStitchTests(unittest.TestCase):
    def test_reconstructs_verified_overlap_and_silent_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.wav"
            second = root / "second.wav"
            third = root / "third.wav"
            _write_wav(first, list(range(20)))
            _write_wav(second, list(range(10, 30)))
            _write_wav(third, list(range(40, 50)))
            clips = [
                ContextClip("a", first, 0.0, 2.0),
                ContextClip("b", second, 1.0, 3.0),
                ContextClip("c", third, 4.0, 5.0),
            ]

            metadata = stitch_pcm_wav(clips, root / "stitched.wav")

            self.assertEqual(metadata["duration_sec"], 5.0)
            self.assertEqual(metadata["verified_overlap_duration_sec"], 1.0)
            self.assertEqual(metadata["gap_duration_sec"], 1.0)
            with wave.open(str(root / "stitched.wav"), "rb") as stitched:
                self.assertEqual(stitched.getnframes(), 50)

    def test_rejects_nonidentical_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.wav"
            second = root / "second.wav"
            _write_wav(first, [1] * 20)
            _write_wav(second, [2] * 20)
            clips = [
                ContextClip("a", first, 0.0, 2.0),
                ContextClip("b", second, 1.0, 3.0),
            ]

            with self.assertRaisesRegex(ValueError, "overlap mismatch"):
                stitch_pcm_wav(clips, root / "stitched.wav")

    def test_splits_runs_on_large_gap(self) -> None:
        clips = [
            ContextClip("a", Path("a.wav"), 0.0, 2.0),
            ContextClip("b", Path("b.wav"), 1.0, 3.0),
            ContextClip("c", Path("c.wav"), 8.0, 9.0),
            ContextClip("d", Path("d.wav"), 9.5, 10.0),
        ]

        runs = contiguous_runs(clips, max_gap_sec=1.0)

        self.assertEqual([[clip.call_id for clip in run] for run in runs], [["a", "b"], ["c", "d"]])
