from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.gladia_stt import (
    configuration,
    configuration_digest,
    normalize_response,
    run_packet,
    transcribe,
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
    def __init__(
        self,
        *,
        post_responses: list[_Response],
        get_responses: list[_Response],
    ) -> None:
        self.post_responses = list(post_responses)
        self.get_responses = list(get_responses)
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[tuple[str, dict]] = []
        self.deletes: list[tuple[str, dict]] = []
        self.closed = False

    def post(self, url: str, **kwargs) -> _Response:
        self.posts.append((url, kwargs))
        return self.post_responses.pop(0)

    def get(self, url: str, **kwargs) -> _Response:
        self.gets.append((url, kwargs))
        return self.get_responses.pop(0)

    def delete(self, url: str, **kwargs) -> _Response:
        self.deletes.append((url, kwargs))
        return _Response(202, {})

    def close(self) -> None:
        self.closed = True


def _completed_response() -> dict:
    return {
        "id": "job-1",
        "status": "done",
        "custom_metadata": {"azcall_source_id": "source"},
        "result": {
            "metadata": {"audio_duration": 1.0},
            "transcription": {
                "full_transcript": "Salam, buyurun Ödəniş gecikib",
                "languages": ["az"],
                "utterances": [
                    {
                        "start": 0.1,
                        "end": 0.4,
                        "confidence": 0.95,
                        "channel": 0,
                        "speaker": 0,
                        "language": "az",
                        "text": "Salam, buyurun",
                        "words": [
                            {
                                "word": "Salam",
                                "start": 0.1,
                                "end": 0.2,
                                "confidence": 0.97,
                            },
                            {
                                "word": "buyurun",
                                "start": 0.25,
                                "end": 0.4,
                                "confidence": 0.93,
                            },
                        ],
                    },
                    {
                        "start": 0.5,
                        "end": 0.9,
                        "confidence": 0.9,
                        "channel": 0,
                        "speaker": 1,
                        "language": "az",
                        "text": "Ödəniş gecikib",
                        "words": [
                            {
                                "word": "Ödəniş",
                                "start": 0.5,
                                "end": 0.65,
                                "confidence": 0.91,
                            },
                            {
                                "word": "gecikib",
                                "start": 0.7,
                                "end": 0.9,
                                "confidence": 0.89,
                            },
                        ],
                    },
                ],
            },
        },
    }


class GladiaSttTests(unittest.TestCase):
    def test_configuration_pins_azerbaijani_solaria_one_and_two_speakers(self) -> None:
        value = configuration()
        self.assertEqual(value["model"], "solaria-1")
        self.assertEqual(value["languages"], ["az"])
        self.assertEqual(value["max_speakers"], 2)
        with self.assertRaisesRegex(ValueError, "code_switching"):
            configuration(languages=["az", "ru"])
        with self.assertRaisesRegex(ValueError, "speaker bounds"):
            configuration(min_speakers=3, max_speakers=2)

    def test_transport_uploads_creates_polls_and_deletes_transient_job(self) -> None:
        session = _Session(
            post_responses=[
                _Response(503, {"message": "temporary"}),
                _Response(200, {"audio_url": "https://api.gladia.io/file/audio-1"}),
                _Response(201, {"id": "job-1"}),
            ],
            get_responses=[
                _Response(200, {"status": "queued"}),
                _Response(200, _completed_response()),
            ],
        )
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result, elapsed, request_count = transcribe(
                audio_path=audio,
                api_key="secret",
                poll_interval_sec=0,
                max_attempts=2,
                retry_delay_sec=0,
                session=session,
            )
            source_id = file_source_id(audio)

        self.assertEqual(result["status"], "done")
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(request_count, 5)
        create_request = session.posts[-1][1]
        self.assertEqual(create_request["json"]["model"], "solaria-1")
        self.assertEqual(
            create_request["json"]["language_config"],
            {"languages": ["az"], "code_switching": False},
        )
        self.assertEqual(create_request["json"]["diarization_config"]["max_speakers"], 2)
        self.assertEqual(
            create_request["json"]["custom_metadata"]["azcall_source_id"], source_id
        )
        self.assertNotIn("secret", json.dumps(create_request["json"]))
        self.assertEqual(len(session.deletes), 1)
        self.assertTrue(session.deletes[0][0].endswith("/pre-recorded/job-1"))

    def test_normalizes_native_words_and_speakers_without_fabricating_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            response = _completed_response()
            response["custom_metadata"]["azcall_source_id"] = file_source_id(audio)
            result = normalize_response(
                response=response,
                audio_path=audio,
                elapsed_sec=0.2,
                request_count=4,
            )

        segments = result["transcript"]["segments"]
        self.assertEqual([row["speaker"] for row in segments], ["speaker_0", "speaker_1"])
        self.assertEqual({row["role"] for row in segments}, {"unknown"})
        self.assertEqual(segments[0]["words"][0]["text"], "Salam")
        self.assertEqual(segments[0]["words"][0]["probability"], 0.97)
        self.assertTrue(result["capabilities"]["word_timestamps_returned"])
        self.assertTrue(result["capabilities"]["speaker_labels_returned"])
        self.assertFalse(result["role_identity"]["verified"])
        self.assertFalse(result["evaluation_capabilities"]["segment_roles"])
        self.assertFalse(result["production_eligible"])

    def test_rejects_full_transcript_utterance_disagreement(self) -> None:
        response = _completed_response()
        response["result"]["transcription"]["full_transcript"] = "Başqa mətn"
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            response["custom_metadata"]["azcall_source_id"] = file_source_id(audio)
            with self.assertRaisesRegex(ValueError, "disagree"):
                normalize_response(
                    response=response,
                    audio_path=audio,
                    elapsed_sec=0.2,
                    request_count=4,
                )

    def test_rejects_provider_result_for_a_different_audio_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "source metadata"):
                normalize_response(
                    response=_completed_response(),
                    audio_path=audio,
                    elapsed_sec=0.2,
                    request_count=4,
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
            config = configuration()
            cached = {
                "status": "completed",
                "source_id": source_id,
                "provider": "gladia",
                "model": "solaria-1",
                "configuration_digest": configuration_digest(config),
                "summary": {
                    "status": "completed",
                    "word_count": 1,
                    "speaker_ids": ["speaker_0"],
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
                    languages=[],
                )


if __name__ == "__main__":
    unittest.main()
