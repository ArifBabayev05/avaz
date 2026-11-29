from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from azcall.gemini_audio_adjudicator import (
    adjudicate,
    build_prompt,
    domain_examples_digest,
)
from azcall.gemini_transcribe import content_id


def write_wav(path: Path) -> None:
    samples = np.zeros(8000, dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())


def candidate(source_id: str, model: str, text: str) -> dict:
    return {
        "source_id": source_id,
        "model": model,
        "transcript": {
            "text": text,
            "segments": [{"role": "operator", "text": text}],
        },
    }


class FakeFiles:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.uploaded: list[Path] = []

    def upload(self, *, file: Path) -> object:
        self.uploaded.append(file)
        return SimpleNamespace(name="files/private-audio")

    def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class FakeModels:
    def __init__(self, *, fail: bool) -> None:
        self.fail = fail

    def generate_content(self, **kwargs) -> object:
        if self.fail:
            raise RuntimeError("provider failed")
        return SimpleNamespace(
            text=(
                '{"segments":['
                '{"role":"operator","text":"Salam buyurun"},'
                '{"role":"customer","text":"Salam"}]}'
            )
        )


class FakeInteractions:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def create(self, **kwargs) -> object:
        self.requests.append(kwargs)
        return SimpleNamespace(
            output_text=(
                '{"segments":['
                '{"role":"operator","text":"Salam buyurun"},'
                '{"role":"customer","text":"Salam"}]}'
            )
        )


class FakeClient:
    instances: list["FakeClient"] = []
    fail = False

    def __init__(self, *, api_key: str) -> None:
        self.files = FakeFiles()
        self.models = FakeModels(fail=self.fail)
        self.interactions = FakeInteractions()
        self.closed = False
        self.instances.append(self)

    def close(self) -> None:
        self.closed = True


class GeminiAudioAdjudicatorTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeClient.instances.clear()
        FakeClient.fail = False

    def test_requires_both_candidate_texts(self) -> None:
        with self.assertRaisesRegex(ValueError, "adjudicator candidates"):
            build_prompt(
                {"transcript": {"text": ""}},
                {"transcript": {"text": "Salam"}},
            )

    def test_role_grounded_prompt_requires_exact_once_and_role_continuity(self) -> None:
        prompt = build_prompt(
            candidate("a" * 16, "first", "Salam"),
            candidate("a" * 16, "second", "Salam buyurun"),
            prompt_version="role-grounded-verbatim-v2",
        )

        self.assertIn("exactly once", prompt)
        self.assertIn("voice continuity", prompt)
        self.assertIn("all audible numbers", prompt)

    def test_multi_evidence_prompt_renders_additional_candidate(self) -> None:
        prompt = build_prompt(
            candidate("a" * 16, "first", "Salam"),
            candidate("a" * 16, "second", "Salam buyurun"),
            prompt_version="conservative-multi-evidence-v3",
            additional_candidates=(
                candidate("a" * 16, "third", "Salam bəli"),
            ),
        )

        self.assertIn("CANDIDATE C", prompt)
        self.assertIn("Salam bəli", prompt)

    def test_gold_adapted_prompt_keeps_examples_separate_from_target(self) -> None:
        examples = (
            {
                "example_id": "training-1",
                "candidate_text": "an barə",
                "verified_text": "anbara",
            },
        )
        prompt = build_prompt(
            candidate("a" * 16, "first", "Salam"),
            candidate("a" * 16, "second", "Salam buyurun"),
            prompt_version="gold-adapted-multi-evidence-v4",
            domain_examples=examples,
        )

        self.assertIn("not the target call", prompt)
        self.assertIn("Imperfect recognition: an barə", prompt)
        self.assertIn("Verified verbatim audio: anbara", prompt)
        self.assertEqual(domain_examples_digest(examples), domain_examples_digest(examples))

    def test_domain_examples_require_gold_adapted_prompt(self) -> None:
        with self.assertRaisesRegex(ValueError, "gold-adapted"):
            build_prompt(
                candidate("a" * 16, "first", "Salam"),
                candidate("a" * 16, "second", "Salam buyurun"),
                domain_examples=(
                    {"candidate_text": "salam", "verified_text": "salam"},
                ),
            )

    def test_normalizes_response_and_deletes_remote_audio(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            result = adjudicate(
                audio_path=audio,
                api_key="test-key",
                first=candidate(source_id, "production", "Salam buyurun"),
                second=candidate(source_id, "transcribe", "Salam buyur"),
                client_factory=FakeClient,
                prompt_version="gold-adapted-multi-evidence-v4",
                domain_examples=(
                    {
                        "example_id": "training-1",
                        "candidate_text": "an barə",
                        "verified_text": "anbara",
                    },
                ),
            )

        self.assertEqual(result["transcript"]["text"], "Salam buyurun Salam")
        self.assertEqual(
            [segment["role"] for segment in result["transcript"]["segments"]],
            ["operator", "customer"],
        )
        self.assertEqual(result["transcript"]["segments"][-1]["end"], 1.0)
        self.assertEqual(FakeClient.instances[0].files.deleted, ["files/private-audio"])
        self.assertTrue(FakeClient.instances[0].closed)
        self.assertEqual(result["capabilities"]["domain_example_count"], 1)
        self.assertEqual(
            result["capabilities"]["domain_examples_digest"],
            domain_examples_digest(
                (
                    {
                        "example_id": "training-1",
                        "candidate_text": "an barə",
                        "verified_text": "anbara",
                    },
                )
            ),
        )

    def test_mismatched_source_fails_before_upload(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            with self.assertRaisesRegex(ValueError, "content id"):
                adjudicate(
                    audio_path=audio,
                    api_key="test-key",
                    first=candidate("wrong", "production", "Salam"),
                    second=candidate("wrong", "transcribe", "Salam"),
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances, [])

    def test_inline_audio_avoids_remote_file_upload(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            result = adjudicate(
                audio_path=audio,
                api_key="test-key",
                first=candidate(source_id, "production", "Salam buyurun"),
                second=candidate(source_id, "transcribe", "Salam buyur"),
                audio_transport="inline",
                client_factory=FakeClient,
            )

        self.assertEqual(result["capabilities"]["audio_transport"], "inline")
        self.assertEqual(FakeClient.instances[0].files.uploaded, [])
        self.assertEqual(FakeClient.instances[0].files.deleted, [])
        self.assertTrue(FakeClient.instances[0].closed)

    def test_omni_model_uses_interactions_api_with_inline_audio(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            result = adjudicate(
                audio_path=audio,
                api_key="test-key",
                first=candidate(source_id, "production", "Salam buyurun"),
                second=candidate(source_id, "transcribe", "Salam buyur"),
                model="gemini-omni-1.1-flash",
                client_factory=FakeClient,
            )

        request = FakeClient.instances[0].interactions.requests[0]
        self.assertEqual(request["input"][0]["type"], "audio")
        self.assertEqual(request["input"][0]["mime_type"], "audio/wav")
        self.assertTrue(request["input"][0]["data"])
        self.assertEqual(result["capabilities"]["api_surface"], "interactions")
        self.assertEqual(FakeClient.instances[0].files.uploaded, [])
        self.assertEqual(FakeClient.instances[0].files.deleted, [])

    def test_rejects_unknown_audio_transport_before_client_creation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            with self.assertRaisesRegex(ValueError, "audio transport"):
                adjudicate(
                    audio_path=audio,
                    api_key="test-key",
                    first=candidate(source_id, "production", "Salam"),
                    second=candidate(source_id, "transcribe", "Salam"),
                    audio_transport="unknown",
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances, [])

    def test_invalid_timeout_fails_before_upload(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            with self.assertRaisesRegex(ValueError, "timeout"):
                adjudicate(
                    audio_path=audio,
                    api_key="test-key",
                    first=candidate(source_id, "production", "Salam"),
                    second=candidate(source_id, "transcribe", "Salam"),
                    timeout_sec=0,
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances, [])

    def test_rejects_invalid_thinking_level_before_upload(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            with self.assertRaisesRegex(ValueError, "thinking level"):
                adjudicate(
                    audio_path=audio,
                    api_key="test-key",
                    first=candidate(source_id, "production", "Salam"),
                    second=candidate(source_id, "transcribe", "Salam"),
                    thinking_level="extreme",
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances, [])

    def test_remote_audio_is_deleted_when_provider_fails(self) -> None:
        FakeClient.fail = True
        with tempfile.TemporaryDirectory() as raw:
            audio = Path(raw) / "call.wav"
            write_wav(audio)
            source_id = content_id(audio)
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                adjudicate(
                    audio_path=audio,
                    api_key="test-key",
                    first=candidate(source_id, "production", "Salam"),
                    second=candidate(source_id, "transcribe", "Salam"),
                    client_factory=FakeClient,
                )
        self.assertEqual(FakeClient.instances[0].files.deleted, ["files/private-audio"])
        self.assertTrue(FakeClient.instances[0].closed)


if __name__ == "__main__":
    unittest.main()
