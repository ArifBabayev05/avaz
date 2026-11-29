from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.modulate_stt import (
    configuration,
    configuration_digest,
    normalize_response,
    run_packet,
    transcribe,
    validate_custom_terms,
)
from azcall.stt_benchmark import file_source_id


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
    def __init__(self, responses: list[_Response]) -> None:
        self.responses = list(responses)
        self.posts: list[tuple[str, dict]] = []

    def post(self, url: str, **kwargs) -> _Response:
        self.posts.append((url, kwargs))
        return self.responses.pop(0)


def _provider_response() -> dict:
    return {
        "text": "Salam, buyurun Ödəniş gecikib",
        "duration_ms": 1000,
        "utterances": [
            {
                "utterance_uuid": "u1",
                "text": "Salam, buyurun",
                "start_ms": 100,
                "duration_ms": 300,
                "speaker": 1,
                "language": "az",
            },
            {
                "utterance_uuid": "u2",
                "text": "Ödəniş gecikib",
                "start_ms": 500,
                "duration_ms": 350,
                "speaker": 2,
                "language": "az",
            },
        ],
    }


class ModulateSttTests(unittest.TestCase):
    def test_custom_terms_are_deduplicated_and_bounded(self) -> None:
        self.assertEqual(
            validate_custom_terms([" Kontakt ", "kontakt", "ödəniş"]),
            ["Kontakt", "ödəniş"],
        )
        with self.assertRaisesRegex(ValueError, "blank"):
            validate_custom_terms([""])
        with self.assertRaisesRegex(ValueError, "8000"):
            validate_custom_terms(["x" * 8000])

    def test_http_contract_retries_and_keeps_key_out_of_form_data(self) -> None:
        session = _Session(
            [_Response(503, {"detail": "temporary"}), _Response(200, _provider_response())]
        )
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            response, elapsed, attempts = transcribe(
                audio_path=audio,
                api_key="secret",
                custom_terms=["Kontakt Home"],
                max_attempts=2,
                retry_delay_sec=0,
                session=session,
            )

        self.assertEqual(response["text"], _provider_response()["text"])
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(attempts, 2)
        request = session.posts[-1][1]
        self.assertEqual(request["headers"]["X-API-Key"], "secret")
        self.assertEqual(request["data"]["language"], "az")
        self.assertEqual(request["data"]["speaker_diarization"], "true")
        self.assertEqual(
            json.loads(request["data"]["config"])["custom_terms"],
            ["Kontakt Home"],
        )
        self.assertNotIn("secret", json.dumps(request["data"]))

    def test_normalizes_utterance_timing_without_fabricating_roles_or_words(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=_provider_response(),
                audio_path=audio,
                elapsed_sec=0.2,
                attempt_count=1,
            )

        segments = result["transcript"]["segments"]
        self.assertEqual([segment["speaker"] for segment in segments], ["speaker_1", "speaker_2"])
        self.assertEqual({segment["role"] for segment in segments}, {"unknown"})
        self.assertEqual([segment["words"] for segment in segments], [[], []])
        self.assertFalse(result["capabilities"]["word_timestamps_returned"])
        self.assertTrue(result["capabilities"]["speaker_labels_returned"])
        self.assertFalse(result["role_identity"]["verified"])
        self.assertFalse(result["evaluation_capabilities"]["segment_roles"])

    def test_rejects_disagreement_between_full_text_and_utterances(self) -> None:
        response = _provider_response()
        response["text"] = "Başqa mətn"
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "disagree"):
                normalize_response(
                    response=response,
                    audio_path=audio,
                    elapsed_sec=0.2,
                    attempt_count=1,
                )

    def test_packet_source_mismatch_fails_before_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            (packet / "audio").mkdir(parents=True)
            audio = packet / "audio" / "call_01.wav"
            _silent_wav(audio)
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "wrong-source",
                                "audio_file": "audio/call_01.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            called = False

            def forbidden(**kwargs):
                nonlocal called
                called = True
                raise AssertionError("provider must not be called")

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                run_packet(
                    packet_dir=packet,
                    output_dir=root / "output",
                    api_key="secret",
                    transcriber=forbidden,
                )
            self.assertFalse(called)

    def test_packet_cache_requires_exact_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            output = root / "output"
            (packet / "audio").mkdir(parents=True)
            output.mkdir()
            audio = packet / "audio" / "call_01.wav"
            _silent_wav(audio)
            source_id = file_source_id(audio)
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source_id,
                                "audio_file": "audio/call_01.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            config = configuration(language="az", diarize=True)
            cached = {
                "status": "completed",
                "source_id": source_id,
                "provider": "modulate",
                "model": "velma-2-stt-batch",
                "configuration_digest": configuration_digest(config),
                "summary": {
                    "status": "completed",
                    "word_count": 1,
                    "speaker_ids": ["speaker_1"],
                },
            }
            (output / "call_01.json").write_text(
                json.dumps(cached), encoding="utf-8"
            )

            summary = run_packet(
                packet_dir=packet,
                output_dir=output,
                api_key="unused-for-cache",
            )
            self.assertTrue(summary["operationally_complete"])
            self.assertEqual(summary["cache_hit_count"], 1)

            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                run_packet(
                    packet_dir=packet,
                    output_dir=output,
                    api_key="unused-for-cache",
                    language=None,
                )


if __name__ == "__main__":
    unittest.main()
