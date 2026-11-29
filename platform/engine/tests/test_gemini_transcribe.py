from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from azcall.gemini_transcribe import (
    _repair_word_timestamps,
    custom_vocabulary_fingerprint,
    generation_config,
    transcribe,
    validate_cached_transcribe_configuration,
)
from azcall.gemini_transcribe_cli import _is_fatal_quota_error


def write_wav(path: Path) -> None:
    samples = np.zeros(8000, dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())


class FakeFiles:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def upload(self, *, file: Path) -> object:
        return SimpleNamespace(
            name="files/private-audio", uri="gemini://private-audio", mime_type="audio/wav"
        )

    def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class FakeInteractions:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def create(self, **kwargs) -> object:
        if self.fail:
            raise RuntimeError("provider failed")
        annotations = [
            SimpleNamespace(
                type="word_info",
                text="Salam",
                speaker="spk_1",
                start_offset="0.100s",
                end_offset="0.500s",
            ),
            SimpleNamespace(
                type="word_info",
                text="buyurun",
                speaker="spk_2",
                start_offset="0.600s",
                end_offset="0.900s",
            ),
        ]
        content = SimpleNamespace(annotations=annotations)
        return SimpleNamespace(
            output_text="Salam buyurun",
            steps=[SimpleNamespace(content=[content])],
        )


class FakeClient:
    instances: list["FakeClient"] = []
    fail = False

    def __init__(self, *, api_key: str) -> None:
        self.files = FakeFiles()
        self.interactions = FakeInteractions(fail=self.fail)
        self.instances.append(self)


class GeminiTranscribeTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeClient.instances.clear()
        FakeClient.fail = False

    def test_invalid_provider_combinations_fail_before_upload(self) -> None:
        with self.assertRaisesRegex(ValueError, "custom vocabulary"):
            generation_config(
                custom_vocabulary=("AzCall",), word_timestamps=True
            )
        with self.assertRaisesRegex(ValueError, "diarization"):
            generation_config(custom_vocabulary=("AzCall",), diarize=True)
        with self.assertRaisesRegex(ValueError, "smart mode"):
            generation_config(mode="smart", diarize=True)

    def test_auto_language_uses_empty_language_code_list(self) -> None:
        config = generation_config(language_codes=())
        self.assertEqual(
            config["transcription_config"]["language_codes"],
            [],
        )

    def test_detects_only_fatal_current_quota_errors(self) -> None:
        self.assertTrue(
            _is_fatal_quota_error(
                RuntimeError(
                    "You exceeded your current quota; check your plan and billing details"
                )
            )
        )
        self.assertFalse(
            _is_fatal_quota_error(RuntimeError("temporary 429 retry after 10 seconds"))
        )

    def test_cached_configuration_rejects_model_and_vocabulary_changes(self) -> None:
        result = {
            "model": "gemini-3.5-transcribe",
            "capabilities": {
                "mode": "verbatim",
                "language_codes": [],
                "custom_vocabulary_count": 1,
                "custom_vocabulary_sha256": custom_vocabulary_fingerprint(
                    ("Birbank",)
                ),
                "speaker_diarization_requested": False,
                "word_timestamps_requested": False,
            },
        }
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            validate_cached_transcribe_configuration(
                result,
                model="different-model",
                mode="verbatim",
                language_codes=(),
                custom_vocabulary=("Birbank",),
                diarize=False,
                word_timestamps=False,
            )
        with self.assertRaisesRegex(ValueError, "vocabulary fingerprint"):
            validate_cached_transcribe_configuration(
                result,
                model="gemini-3.5-transcribe",
                mode="verbatim",
                language_codes=(),
                custom_vocabulary=("Kapital Bank",),
                diarize=False,
                word_timestamps=False,
            )

    def test_word_annotations_are_normalized_and_remote_file_is_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio_path = Path(raw) / "call.wav"
            write_wav(audio_path)
            result = transcribe(
                audio_path=audio_path,
                api_key="test-key",
                diarize=True,
                word_timestamps=True,
                client_factory=FakeClient,
            )

        self.assertEqual(result["transcript"]["text"], "Salam buyurun")
        self.assertEqual(result["capabilities"]["speaker_count"], 2)
        self.assertEqual(result["capabilities"]["word_timestamp_count"], 2)
        self.assertEqual(
            [word["speaker"] for segment in result["transcript"]["segments"] for word in segment["words"]],
            [0, 1],
        )
        self.assertEqual(FakeClient.instances[0].files.deleted, ["files/private-audio"])

    def test_non_monotonic_provider_timestamps_are_clamped_and_audited(self) -> None:
        words = [
            {"text": "21", "start": 8.4, "end": 1.0},
            {"text": "10", "start": 1.0, "end": 9.6},
            {"text": "92", "start": 9.6, "end": 10.4},
            {"text": "il", "start": 10.4, "end": 10.5},
            {"text": "bir", "start": 1.6, "end": 11.7},
        ]

        repaired = _repair_word_timestamps(words, audio_duration_sec=12.0)

        self.assertEqual(repaired, 3)
        self.assertEqual(
            [(word["start"], word["end"]) for word in words],
            [(8.4, 8.4), (8.4, 9.6), (9.6, 10.4), (10.4, 10.5), (10.5, 11.7)],
        )
        self.assertEqual(
            words[0]["timestamp_repair"]["reason"],
            "non_monotonic_provider_offset",
        )

    def test_remote_file_is_deleted_when_transcription_fails(self) -> None:
        FakeClient.fail = True
        with tempfile.TemporaryDirectory() as raw:
            audio_path = Path(raw) / "call.wav"
            write_wav(audio_path)
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                transcribe(
                    audio_path=audio_path,
                    api_key="test-key",
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances[0].files.deleted, ["files/private-audio"])


if __name__ == "__main__":
    unittest.main()
