from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.assemblyai_stt import (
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

    def post(self, url: str, **kwargs) -> _Response:
        self.posts.append((url, kwargs))
        return self.post_responses.pop(0)

    def get(self, url: str, **kwargs) -> _Response:
        self.gets.append((url, kwargs))
        return self.get_responses.pop(0)

    def delete(self, url: str, **kwargs) -> _Response:
        self.deletes.append((url, kwargs))
        return _Response(200, {"status": "deleted"})

    def close(self) -> None:
        pass


def _completed_response() -> dict:
    return {
        "id": "transcript-1",
        "status": "completed",
        "speech_model_used": "universal-2",
        "language_code": "az",
        "audio_duration": 1.0,
        "text": "Salam, buyurun Ödəniş gecikib",
        "utterances": [
            {
                "start": 100,
                "end": 400,
                "confidence": 0.95,
                "speaker": "A",
                "text": "Salam, buyurun",
                "words": [
                    {
                        "text": "Salam",
                        "start": 100,
                        "end": 200,
                        "confidence": 0.97,
                        "speaker": "A",
                    },
                    {
                        "text": "buyurun",
                        "start": 250,
                        "end": 400,
                        "confidence": 0.93,
                        "speaker": "A",
                    },
                ],
            },
            {
                "start": 500,
                "end": 900,
                "confidence": 0.9,
                "speaker": "B",
                "text": "Ödəniş gecikib",
                "words": [
                    {
                        "text": "Ödəniş",
                        "start": 500,
                        "end": 650,
                        "confidence": 0.91,
                        "speaker": "B",
                    },
                    {
                        "text": "gecikib",
                        "start": 700,
                        "end": 900,
                        "confidence": 0.89,
                        "speaker": "B",
                    },
                ],
            },
        ],
    }


class AssemblyAiSttTests(unittest.TestCase):
    def test_configuration_pins_azerbaijani_universal_two(self) -> None:
        value = configuration()
        self.assertEqual(value["speech_models"], ["universal-2"])
        self.assertEqual(value["language_code"], "az")
        self.assertEqual(value["speakers_expected"], 2)
        with self.assertRaisesRegex(ValueError, "between 1 and 10"):
            configuration(speakers_expected=11)

    def test_transport_uploads_creates_polls_and_deletes_transcript(self) -> None:
        session = _Session(
            post_responses=[
                _Response(503, {"error": "temporary"}),
                _Response(200, {"upload_url": "https://cdn.assemblyai.com/audio-1"}),
                _Response(200, {"id": "transcript-1", "status": "queued"}),
            ],
            get_responses=[
                _Response(200, {"status": "processing"}),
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

        self.assertEqual(result["status"], "completed")
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(request_count, 5)
        upload_request = session.posts[1][1]
        self.assertEqual(
            upload_request["headers"]["Content-Type"], "application/octet-stream"
        )
        create_request = session.posts[-1][1]
        self.assertEqual(create_request["json"]["speech_models"], ["universal-2"])
        self.assertEqual(create_request["json"]["language_code"], "az")
        self.assertEqual(create_request["json"]["speakers_expected"], 2)
        self.assertNotIn("secret", json.dumps(create_request["json"]))
        self.assertEqual(len(session.deletes), 1)
        self.assertTrue(session.deletes[0][0].endswith("/transcript/transcript-1"))

    def test_normalizes_millisecond_words_and_speakers_without_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=_completed_response(),
                audio_path=audio,
                elapsed_sec=0.2,
                request_count=4,
            )

        segments = result["transcript"]["segments"]
        self.assertEqual([row["speaker"] for row in segments], ["speaker_A", "speaker_B"])
        self.assertEqual({row["role"] for row in segments}, {"unknown"})
        self.assertEqual(segments[0]["words"][0]["start"], 0.1)
        self.assertEqual(segments[0]["words"][0]["probability"], 0.97)
        self.assertTrue(result["capabilities"]["word_timestamps_returned"])
        self.assertTrue(result["capabilities"]["speaker_labels_returned"])
        self.assertFalse(result["role_identity"]["verified"])
        self.assertFalse(result["production_eligible"])

    def test_rejects_hidden_model_fallback_or_wrong_language(self) -> None:
        response = _completed_response()
        response["speech_model_used"] = "universal-3-pro"
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "pinned Universal-2"):
                normalize_response(
                    response=response,
                    audio_path=audio,
                    elapsed_sec=0.2,
                    request_count=4,
                )

    def test_rejects_full_transcript_utterance_disagreement(self) -> None:
        response = _completed_response()
        response["text"] = "Başqa mətn"
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "disagree"):
                normalize_response(
                    response=response,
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
                "provider": "assemblyai",
                "model": "universal-2",
                "configuration_digest": configuration_digest(config),
                "summary": {
                    "status": "completed",
                    "word_count": 1,
                    "speaker_ids": ["speaker_A"],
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
                    speakers_expected=3,
                )


if __name__ == "__main__":
    unittest.main()
