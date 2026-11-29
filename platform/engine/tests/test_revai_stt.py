from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.revai_stt import (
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
        return _Response(204, {})

    def close(self) -> None:
        pass


def _job(source_id: str, status: str = "transcribed") -> dict:
    return {
        "id": "job-1",
        "status": status,
        "type": "async",
        "metadata": source_id,
        "language": "az",
        "duration_seconds": 1.0,
    }


def _transcript() -> dict:
    return {
        "monologues": [
            {
                "speaker": 0,
                "elements": [
                    {
                        "type": "text",
                        "value": "Salam",
                        "ts": 0.1,
                        "end_ts": 0.2,
                        "confidence": 0.97,
                    },
                    {
                        "type": "punct",
                        "value": ",",
                        "ts": None,
                        "end_ts": None,
                        "confidence": None,
                    },
                    {
                        "type": "punct",
                        "value": " ",
                        "ts": None,
                        "end_ts": None,
                        "confidence": None,
                    },
                    {
                        "type": "text",
                        "value": "buyurun",
                        "ts": 0.25,
                        "end_ts": 0.4,
                        "confidence": 0.93,
                    },
                ],
            },
            {
                "speaker": 1,
                "elements": [
                    {
                        "type": "text",
                        "value": "Ödəniş",
                        "ts": 0.5,
                        "end_ts": 0.65,
                        "confidence": 0.91,
                    },
                    {
                        "type": "punct",
                        "value": " ",
                        "ts": None,
                        "end_ts": None,
                        "confidence": None,
                    },
                    {
                        "type": "text",
                        "value": "gecikib",
                        "ts": 0.7,
                        "end_ts": 0.9,
                        "confidence": 0.89,
                    },
                ],
            },
        ]
    }


class RevAiSttTests(unittest.TestCase):
    def test_configuration_forces_azerbaijani_without_fake_model_pin(self) -> None:
        value = configuration()
        self.assertEqual(value["language"], "az")
        self.assertEqual(value["model_selection"], "provider_non_english_default")
        self.assertFalse(value["skip_diarization"])
        self.assertTrue(configuration(diarize=False)["skip_diarization"])

    def test_transport_uses_multipart_contract_polls_fetches_and_deletes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            source_id = file_source_id(audio)
            session = _Session(
                post_responses=[_Response(201, _job(source_id, "in_progress"))],
                get_responses=[
                    _Response(200, _job(source_id)),
                    _Response(200, _transcript()),
                ],
            )
            transcript, job, elapsed, request_count = transcribe(
                audio_path=audio,
                access_token="secret",
                poll_interval_sec=0,
                retry_delay_sec=0,
                session=session,
            )

        self.assertEqual(job["status"], "transcribed")
        self.assertEqual(len(transcript["monologues"]), 2)
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(request_count, 3)
        files = session.posts[0][1]["files"]
        self.assertEqual(files["media"][0], "sample.wav")
        options = json.loads(files["options"][1])
        self.assertEqual(options["metadata"], source_id)
        self.assertEqual(options["language"], "az")
        self.assertFalse(options["skip_diarization"])
        self.assertNotIn("transcriber", options)
        self.assertNotIn("secret", json.dumps(options))
        self.assertEqual(
            session.gets[-1][1]["headers"]["Accept"],
            "application/vnd.rev.transcript.v1.0+json",
        )
        self.assertEqual(len(session.deletes), 1)

    def test_normalizes_native_words_and_speakers_without_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                transcript=_transcript(),
                job=_job(file_source_id(audio)),
                audio_path=audio,
                elapsed_sec=0.2,
                request_count=3,
            )

        segments = result["transcript"]["segments"]
        self.assertEqual(result["transcript"]["text"], "Salam, buyurun Ödəniş gecikib")
        self.assertEqual([row["speaker"] for row in segments], ["speaker_0", "speaker_1"])
        self.assertEqual({row["role"] for row in segments}, {"unknown"})
        self.assertEqual(segments[0]["words"][0]["start"], 0.1)
        self.assertEqual(segments[0]["words"][0]["probability"], 0.97)
        self.assertTrue(result["capabilities"]["word_timestamps_returned"])
        self.assertFalse(result["role_identity"]["verified"])
        self.assertFalse(result["production_eligible"])

    def test_rejects_provider_source_or_language_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            wrong = _job("wrong-source")
            with self.assertRaisesRegex(ValueError, "metadata"):
                normalize_response(
                    transcript=_transcript(),
                    job=wrong,
                    audio_path=audio,
                    elapsed_sec=0.2,
                    request_count=3,
                )

    def test_rejects_invalid_word_timing(self) -> None:
        transcript = _transcript()
        transcript["monologues"][0]["elements"][-1]["ts"] = 0.05
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "timing is invalid"):
                normalize_response(
                    transcript=transcript,
                    job=_job(file_source_id(audio)),
                    audio_path=audio,
                    elapsed_sec=0.2,
                    request_count=3,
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
                    access_token="secret",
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
                "provider": "rev_ai",
                "model": "non-english-default",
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
                access_token="unused-for-cache",
            )
            self.assertTrue(summary["operationally_complete"])
            self.assertEqual(summary["cache_hit_count"], 1)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                run_packet(
                    packet_dir=packet,
                    output_dir=output,
                    access_token="unused-for-cache",
                    diarize=False,
                )


if __name__ == "__main__":
    unittest.main()
