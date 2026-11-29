from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from azcall.gemini_numeric_verifier import (
    _parse_digit_groups,
    build_prompt,
    candidate_metadata,
    verify,
)


def write_wav(path: Path) -> None:
    samples = np.zeros(8000, dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())


class FakeFiles:
    def __init__(self) -> None:
        self.uploaded: list[Path] = []
        self.deleted: list[str] = []

    def upload(self, *, file: Path) -> object:
        self.uploaded.append(file)
        return SimpleNamespace(name="files/private-audio")

    def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class FakeModels:
    def generate_content(self, **kwargs) -> object:
        return SimpleNamespace(text='{"digit_groups":["051","377","45"]}')


class FakeClient:
    instances: list["FakeClient"] = []

    def __init__(self, *, api_key: str) -> None:
        self.files = FakeFiles()
        self.models = FakeModels()
        self.closed = False
        self.instances.append(self)

    def close(self) -> None:
        self.closed = True


class GeminiNumericVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeClient.instances.clear()

    def test_inline_verifier_preserves_order_and_leading_zeroes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            result = verify(
                audio_path=audio,
                api_key="test-key",
                client_factory=FakeClient,
            )

        self.assertEqual(result["digit_groups"], ["051", "377", "45"])
        self.assertEqual(
            result["numeric_entities"],
            [
                "num:0",
                "num:5",
                "num:1",
                "num:3",
                "num:7",
                "num:7",
                "num:4",
                "num:5",
            ],
        )
        self.assertEqual(FakeClient.instances[0].files.uploaded, [])
        self.assertEqual(FakeClient.instances[0].files.deleted, [])
        self.assertTrue(FakeClient.instances[0].closed)

    def test_files_transport_deletes_remote_audio(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            verify(
                audio_path=audio,
                api_key="test-key",
                audio_transport="files",
                client_factory=FakeClient,
            )

        self.assertEqual(len(FakeClient.instances[0].files.uploaded), 1)
        self.assertEqual(FakeClient.instances[0].files.deleted, ["files/private-audio"])

    def test_rejects_non_digit_or_excessive_output(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-digit"):
            _parse_digit_groups('{"digit_groups":["05A"]}', maximum_digits=48)
        with self.assertRaisesRegex(ValueError, "density"):
            _parse_digit_groups(
                '{"digit_groups":["' + "1" * 49 + '"]}', maximum_digits=48
            )

    def test_empty_numeric_result_is_valid(self) -> None:
        self.assertEqual(
            _parse_digit_groups('{"digit_groups":[]}', maximum_digits=48), []
        )

    def test_candidate_prompt_records_only_normalized_digit_evidence(self) -> None:
        prompt, metadata = build_prompt(
            prompt_version="az-candidate-adjudication-v2",
            candidate_texts=("məbləğ qırx beş manat", "məbləğ 46 manat"),
        )

        self.assertIn('["4", "5"]', prompt)
        self.assertIn('["4", "6"]', prompt)
        self.assertEqual(
            metadata,
            candidate_metadata(("məbləğ qırx beş manat", "məbləğ 46 manat")),
        )

    def test_candidate_prompt_requires_two_transcripts(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires two transcripts"):
            build_prompt(prompt_version="az-candidate-adjudication-v2")


if __name__ == "__main__":
    unittest.main()
