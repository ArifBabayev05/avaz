from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.soniox_stt import (
    domain_context,
    normalize_response,
    run_packet,
    soniox_configuration,
    transcribe,
    validate_cached_configuration,
)


def _silent_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * 8000)


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self) -> dict:
        return self.payload


class _Session:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self.deletes: list[str] = []
        self.status_count = 0

    def post(self, url: str, **kwargs) -> _Response:
        self.posts.append((url, kwargs))
        if url.endswith("/files"):
            return _Response(201, {"id": "file-id"})
        return _Response(201, {"id": "transcription-id", "status": "queued"})

    def get(self, url: str, **kwargs) -> _Response:
        self.gets.append(url)
        if url.endswith("/transcript"):
            return _Response(
                200,
                {
                    "text": "Salam",
                    "tokens": [
                        {
                            "text": " Salam",
                            "start_ms": 100,
                            "end_ms": 400,
                            "confidence": 0.95,
                            "speaker": "1",
                        }
                    ],
                },
            )
        self.status_count += 1
        return _Response(
            200,
            {"status": "processing" if self.status_count == 1 else "completed"},
        )

    def delete(self, url: str, **kwargs) -> _Response:
        self.deletes.append(url)
        return _Response(204, {})


class SonioxSttTests(unittest.TestCase):
    def test_domain_context_is_bounded_and_deduplicated(self) -> None:
        context = domain_context(["Kontakt Home", "yeni məhsul", "YENİ MƏHSUL"])
        self.assertEqual(context["terms"].count("Kontakt Home"), 1)
        self.assertEqual(context["terms"][-1], "yeni məhsul")
        self.assertEqual(context["general"][-1]["key"], "speakers")
        with self.assertRaisesRegex(ValueError, "80 characters"):
            domain_context(["x" * 81])

    def test_normalizes_subword_tokens_and_keeps_speakers_unmapped(self) -> None:
        response = {
            "text": "Salam, buyurun",
            "tokens": [
                {"text": " Sa", "start_ms": 100, "end_ms": 200, "confidence": 0.9, "speaker": "1"},
                {"text": "lam", "start_ms": 200, "end_ms": 300, "confidence": 0.8, "speaker": "1"},
                {"text": ",", "start_ms": 300, "end_ms": 320, "confidence": 0.9, "speaker": "1"},
                {"text": " buy", "start_ms": 500, "end_ms": 650, "confidence": 0.95, "speaker": "2"},
                {"text": "urun", "start_ms": 650, "end_ms": 900, "confidence": 0.85, "speaker": "2"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=response,
                audio_path=audio,
                elapsed_sec=0.2,
                context=domain_context(),
            )
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual([word["text"] for word in words], ["Salam,", "buyurun"])
        self.assertEqual([word["speaker"] for word in words], ["1", "2"])
        self.assertTrue(result["capabilities"]["speaker_labels_returned"])
        self.assertEqual(
            result["role_identity"]["source"],
            "provider_speaker_diarization_unmapped",
        )
        self.assertEqual({word["role"] for word in words}, {"unknown"})

    def test_async_flow_polls_and_cleans_remote_artifacts(self) -> None:
        session = _Session()
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            response, elapsed = transcribe(
                audio_path=audio,
                api_key="secret",
                context=domain_context(),
                timeout_sec=10,
                poll_interval_sec=0,
                session=session,
            )
        self.assertEqual(response["text"], "Salam")
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(session.status_count, 2)
        create_payload = session.posts[1][1]["json"]
        self.assertEqual(create_payload["model"], "stt-async-v5")
        self.assertEqual(create_payload["language_hints"], ["az"])
        self.assertTrue(create_payload["enable_speaker_diarization"])
        self.assertIn("context", create_payload)
        self.assertEqual(len(session.deletes), 2)
        self.assertTrue(session.deletes[0].endswith("/transcriptions/transcription-id"))
        self.assertTrue(session.deletes[1].endswith("/files/file-id"))

    def test_async_flow_can_use_automatic_language_detection(self) -> None:
        session = _Session()
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            transcribe(
                audio_path=audio,
                api_key="secret",
                language_hints=(),
                language_hints_strict=False,
                timeout_sec=10,
                poll_interval_sec=0,
                session=session,
            )

        create_payload = session.posts[1][1]["json"]
        self.assertNotIn("language_hints", create_payload)
        self.assertNotIn("language_hints_strict", create_payload)

    def test_cached_configuration_is_exact_and_context_content_is_hashed(self) -> None:
        first_context = domain_context(["birinci termin"])
        second_context = domain_context(["ikinci termin"])
        result = {
            "provider": "soniox",
            "model": "stt-async-v5",
            "configuration": soniox_configuration(
                language_hints=("az",),
                language_hints_strict=True,
                diarize=True,
                context=first_context,
            ),
        }
        validate_cached_configuration(
            result,
            model="stt-async-v5",
            language_hints=("az",),
            language_hints_strict=True,
            diarize=True,
            context=first_context,
        )
        with self.assertRaisesRegex(ValueError, "configuration"):
            validate_cached_configuration(
                result,
                model="stt-async-v5",
                language_hints=("az",),
                language_hints_strict=True,
                diarize=True,
                context=second_context,
            )

    def test_packet_runner_rejects_cached_model_or_configuration_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            output = root / "output"
            (packet / "audio").mkdir(parents=True)
            output.mkdir()
            (packet / "audio" / "call_01.wav").write_bytes(b"cached")
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source-1",
                                "audio_file": "audio/call_01.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (output / "call_01.json").write_text(
                json.dumps(
                    {
                        "provider": "soniox",
                        "model": "stt-async-v4",
                        "source_id": "source-1",
                        "configuration": soniox_configuration(
                            language_hints=("az",),
                            language_hints_strict=True,
                            diarize=True,
                            context=None,
                        ),
                        "summary": {
                            "status": "completed",
                            "word_count": 1,
                            "speaker_ids": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Cached configuration mismatch"):
                run_packet(
                    packet_dir=packet,
                    output_dir=output,
                    api_key="unused-for-cache",
                    context=None,
                )


if __name__ == "__main__":
    unittest.main()
