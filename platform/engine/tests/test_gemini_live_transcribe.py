from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from azcall.gemini_live_transcribe import (
    automatic_overall_timeout,
    build_live_connect_config,
    custom_vocabulary_fingerprint,
    enforce_text_only_evaluation_contract,
    merge_final_fragment,
    pcm16_chunks,
    validate_cached_live_configuration,
)


class GeminiLiveTranscribeTests(unittest.TestCase):
    @staticmethod
    def _cached_result(*, vocabulary_count: int, fingerprint: str | None) -> dict:
        capabilities = {
            "mode": "verbatim",
            "language_codes": ["az-AZ"],
            "custom_vocabulary_count": vocabulary_count,
        }
        if fingerprint is not None:
            capabilities["custom_vocabulary_sha256"] = fingerprint
        return {
            "capabilities": capabilities,
            "stream_audit": {"chunk_ms": 100, "paced_realtime": True},
        }

    def test_cached_configuration_backfills_empty_vocabulary_fingerprint(self) -> None:
        result = self._cached_result(vocabulary_count=0, fingerprint=None)

        self.assertTrue(
            validate_cached_live_configuration(
                result,
                mode="verbatim",
                language_codes=("az-AZ",),
                custom_vocabulary=(),
                chunk_ms=100,
                pace_audio=True,
            )
        )
        self.assertEqual(
            result["capabilities"]["custom_vocabulary_sha256"],
            custom_vocabulary_fingerprint(()),
        )

    def test_cached_configuration_rejects_different_same_size_vocabulary(self) -> None:
        result = self._cached_result(
            vocabulary_count=1,
            fingerprint=custom_vocabulary_fingerprint(("Birbank",)),
        )

        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            validate_cached_live_configuration(
                result,
                mode="verbatim",
                language_codes=("az-AZ",),
                custom_vocabulary=("Kapital Bank",),
                chunk_ms=100,
                pace_audio=True,
            )

    def test_text_only_contract_removes_fabricated_alignment(self) -> None:
        result = {
            "transcript": {
                "text": "Salam",
                "segments": [{"start": 0.0, "end": 12.0, "text": "Salam"}],
            },
            "diarization": {"turns": []},
        }

        self.assertTrue(enforce_text_only_evaluation_contract(result))
        self.assertEqual(result["transcript"]["segments"], [])
        self.assertEqual(
            result["evaluation_capabilities"],
            {
                "source": "google_gemini_live_input_transcription",
                "text": True,
                "segment_roles": False,
                "time_alignment": False,
                "diarization": False,
            },
        )
        self.assertFalse(enforce_text_only_evaluation_contract(result))

    def test_builds_audio_translation_config_without_extended_asr_fields(self) -> None:
        config = build_live_connect_config(
            model="gemini-3.5-live-translate-preview",
            language_codes=("az-AZ",),
            custom_vocabulary=(),
            mode="verbatim",
            response_modality="audio",
            translation_target_language_code="en",
            echo_target_language=False,
        )

        self.assertEqual(
            [str(value) for value in config.response_modalities],
            ["Modality.AUDIO"],
        )
        self.assertIsNone(config.input_audio_transcription.language_codes)
        self.assertEqual(config.translation_config.target_language_code, "en")
        self.assertIsNotNone(config.output_audio_transcription)

    def test_rejects_translation_with_text_response(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires AUDIO"):
            build_live_connect_config(
                model="gemini-3.5-live-translate-preview",
                language_codes=("az-AZ",),
                custom_vocabulary=(),
                mode="verbatim",
                response_modality="text",
                translation_target_language_code="en",
                echo_target_language=False,
            )

    def test_merge_final_fragment_handles_cumulative_updates(self) -> None:
        fragments: list[str] = []

        merge_final_fragment(fragments, "  salam   sizə ")
        merge_final_fragment(fragments, "salam sizə necəsiniz")
        merge_final_fragment(fragments, "salam sizə")
        merge_final_fragment(fragments, "yaxşıyam")

        self.assertEqual(fragments, ["salam sizə necəsiniz", "yaxşıyam"])

    def test_pcm16_chunks_resamples_8khz_to_100ms_16khz_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "input.wav"
            samples = np.arange(1600, dtype="<i2")
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(8000)
                output.writeframes(samples.tobytes())

            chunks, duration = pcm16_chunks(path, chunk_ms=100)

            self.assertEqual(len(chunks), 2)
            self.assertEqual([len(chunk) for chunk in chunks], [3200, 3200])
            self.assertAlmostEqual(duration, 0.2)

    def test_automatic_timeout_includes_pacing_and_finalization_budget(self) -> None:
        self.assertEqual(
            automatic_overall_timeout(
                streamed_duration_sec=21.0,
                pace_audio=True,
                receive_timeout_sec=15.0,
            ),
            61.0,
        )
        self.assertEqual(
            automatic_overall_timeout(
                streamed_duration_sec=21.0,
                pace_audio=False,
                receive_timeout_sec=5.0,
            ),
            30.0,
        )


if __name__ == "__main__":
    unittest.main()
