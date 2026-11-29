from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from azcall.audio import DecodedAudio
from azcall.chunked_stt import (
    AudioChunk,
    build_chunked_text_result,
    merge_chunk_texts,
    plan_audio_chunks,
    write_audio_chunk,
)


class ChunkedSttTests(unittest.TestCase):
    def decoded(self, duration_sec: float = 70.0) -> DecodedAudio:
        sample_rate = 8000
        samples = np.full((int(duration_sec * sample_rate), 1), 1200, dtype="<i2")
        for start_sec in (23.5, 47.0):
            start = int(start_sec * sample_rate)
            samples[start : start + int(0.3 * sample_rate), 0] = 0
        return DecodedAudio(
            samples=samples,
            sample_rate=sample_rate,
            channels=1,
            sample_width_bits=16,
            codec="pcm_s16le",
            container="wav",
        )

    def test_plans_overlapping_chunks_near_quiet_boundaries(self) -> None:
        chunks = plan_audio_chunks(self.decoded(), target_sec=24, overlap_sec=2.5)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertAlmostEqual(chunks[0].start_sec, 0.0)
        self.assertAlmostEqual(chunks[-1].end_sec, 70.0)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertAlmostEqual(previous.end_sec - current.start_sec, 2.5, places=2)

    def test_short_audio_uses_one_chunk(self) -> None:
        chunks = plan_audio_chunks(self.decoded(20.0), target_sec=24)
        self.assertEqual(chunks, [AudioChunk(index=0, start_sec=0.0, end_sec=20.0)])

    def test_writes_original_pcm_slice(self) -> None:
        decoded = self.decoded(2.0)
        with tempfile.TemporaryDirectory() as root:
            path = write_audio_chunk(
                decoded,
                AudioChunk(index=0, start_sec=0.25, end_sec=1.25),
                Path(root) / "chunk.wav",
            )
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getframerate(), 8000)
                self.assertEqual(audio.getnframes(), 8000)

    def test_merges_exact_boundary_without_repeating_words(self) -> None:
        text, diagnostics = merge_chunk_texts(
            [
                {
                    "index": 0,
                    "start_sec": 0.0,
                    "end_sec": 24.0,
                    "text": "Salam sizi Kontakt Çağrı mərkəzindən narahat edirəm",
                },
                {
                    "index": 1,
                    "start_sec": 21.5,
                    "end_sec": 45.5,
                    "text": "mərkəzindən narahat edirəm buyurun eşidirəm",
                },
            ]
        )

        self.assertEqual(
            text,
            "Salam sizi Kontakt Çağrı mərkəzindən narahat edirəm buyurun eşidirəm",
        )
        self.assertEqual(diagnostics[1]["dropped_prefix_word_count"], 3)

    def test_does_not_remove_single_common_boundary_word(self) -> None:
        text, diagnostics = merge_chunk_texts(
            [
                {"index": 0, "start_sec": 0.0, "end_sec": 24.0, "text": "Bəli"},
                {
                    "index": 1,
                    "start_sec": 21.5,
                    "end_sec": 45.5,
                    "text": "Bəli kartın ödənişidir",
                },
            ]
        )

        self.assertEqual(text, "Bəli Bəli kartın ödənişidir")
        self.assertEqual(diagnostics[1]["dropped_prefix_word_count"], 0)

    def test_builds_private_safe_candidate_metadata(self) -> None:
        result = build_chunked_text_result(
            source_id="source-a",
            model="google/gemini-3.5-flash",
            duration_sec=40.0,
            chunks=[
                {
                    "index": 0,
                    "start_sec": 0.0,
                    "end_sec": 24.0,
                    "text": "Salam buyurun",
                    "elapsed_sec": 1.2,
                    "cost": 0.01,
                },
                {
                    "index": 1,
                    "start_sec": 21.5,
                    "end_sec": 40.0,
                    "text": "Salam kömək istəyirəm",
                    "elapsed_sec": 1.0,
                    "cost": 0.01,
                },
            ],
        )

        self.assertEqual(result["summary"]["chunk_count"], 2)
        self.assertEqual(result["summary"]["cost"], 0.02)
        self.assertEqual(result["transcript"]["language"], "aze")


if __name__ == "__main__":
    unittest.main()
