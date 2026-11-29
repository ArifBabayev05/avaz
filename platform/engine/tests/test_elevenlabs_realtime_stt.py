from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
import wave
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from azcall.elevenlabs_realtime_stt import (
    automatic_overall_timeout,
    build_realtime_url,
    load_cached_result,
    realtime_configuration,
    transcribe,
)


def _silent_wav(path: Path, *, duration_sec: float = 0.2) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * int(8000 * duration_sec))


class _FakeSocket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str] = asyncio.Queue()
        self.incoming.put_nowait(
            json.dumps(
                {
                    "message_type": "session_started",
                    "session_id": "redacted",
                    "config": {
                        "model_id": "scribe_v2_realtime",
                        "audio_format": "pcm_16000",
                        "language_code": "az",
                    },
                }
            )
        )
        self.sent: list[dict] = []

    async def recv(self) -> str:
        return await self.incoming.get()

    async def send(self, payload: str) -> None:
        message = json.loads(payload)
        self.sent.append(message)
        if message.get("commit") is True:
            self.incoming.put_nowait(
                json.dumps(
                    {
                        "message_type": "committed_transcript",
                        "text": "Salam dünya",
                    }
                )
            )
            self.incoming.put_nowait(
                json.dumps(
                    {
                        "message_type": "committed_transcript_with_timestamps",
                        "text": "Salam dünya",
                        "language_code": "az",
                        "words": [
                            {
                                "type": "word",
                                "text": "Salam",
                                "start": 0.01,
                                "end": 0.08,
                                "logprob": -0.1,
                            },
                            {
                                "type": "spacing",
                                "text": " ",
                                "start": 0.08,
                                "end": 0.09,
                            },
                            {
                                "type": "word",
                                "text": "dünya",
                                "start": 0.09,
                                "end": 0.18,
                                "logprob": -0.2,
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            )


class _FakeConnection:
    def __init__(self, socket: _FakeSocket) -> None:
        self.socket = socket

    async def __aenter__(self) -> _FakeSocket:
        return self.socket

    async def __aexit__(self, *_args) -> None:
        return None


class _Connector:
    def __init__(self) -> None:
        self.socket = _FakeSocket()
        self.url = ""
        self.kwargs: dict = {}

    def __call__(self, url: str, **kwargs) -> _FakeConnection:
        self.url = url
        self.kwargs = kwargs
        return _FakeConnection(self.socket)


class ElevenLabsRealtimeSttTests(unittest.TestCase):
    def test_builds_manual_timestamped_aze_url(self) -> None:
        url = build_realtime_url(
            language_code="aze", keyterms=["Kontakt", "hesab nömrəsi"]
        )
        query = parse_qs(urlparse(url).query)

        self.assertEqual(query["model_id"], ["scribe_v2_realtime"])
        self.assertEqual(query["audio_format"], ["pcm_16000"])
        self.assertEqual(query["language_code"], ["aze"])
        self.assertEqual(query["commit_strategy"], ["manual"])
        self.assertEqual(query["include_timestamps"], ["true"])
        self.assertEqual(query["keyterms"], ["Kontakt", "hesab nömrəsi"])

    def test_auto_language_omits_language_query(self) -> None:
        query = parse_qs(urlparse(build_realtime_url(language_code=None)).query)

        self.assertNotIn("language_code", query)

    def test_rejects_more_than_provider_keyterm_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than 50"):
            realtime_configuration(keyterms=[f"term-{index}" for index in range(51)])

    def test_transcribes_with_final_manual_commit_and_timestamps(self) -> None:
        connector = _Connector()
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = transcribe(
                audio_path=audio,
                api_key="secret",
                pace_audio=False,
                connector=connector,
            )

        self.assertEqual(result["text"], "Salam dünya")
        self.assertEqual(result["transcript"]["language"], "az")
        self.assertEqual(result["summary"]["word_count"], 2)
        self.assertEqual(result["summary"]["timestamp_word_count"], 2)
        self.assertTrue(result["capabilities"]["word_timestamps_returned"])
        self.assertFalse(result["capabilities"]["speaker_labels_returned"])
        self.assertEqual(
            result["transcript"]["segments"][0]["role"], "unknown"
        )
        self.assertTrue(connector.socket.sent[-1]["commit"])
        self.assertNotIn("secret", connector.url)
        self.assertEqual(connector.kwargs["additional_headers"]["xi-api-key"], "secret")

    def test_cache_requires_exact_source_model_and_configuration(self) -> None:
        configuration = realtime_configuration(pace_audio=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            value = {
                "status": "completed",
                "provider": "elevenlabs_realtime",
                "model": "scribe_v2_realtime",
                "call_id": "call_01",
                "source_id": "source-a",
                "configuration": configuration,
                "text": "Salam",
            }
            path.write_text(json.dumps(value), encoding="utf-8")

            self.assertEqual(
                load_cached_result(
                    path,
                    call_id="call_01",
                    source_id="source-a",
                    configuration=configuration,
                ),
                value,
            )
            self.assertIsNone(
                load_cached_result(
                    path,
                    call_id="call_01",
                    source_id="source-b",
                    configuration=configuration,
                )
            )
            changed = dict(configuration, language_code=None)
            self.assertIsNone(
                load_cached_result(
                    path,
                    call_id="call_01",
                    source_id="source-a",
                    configuration=changed,
                )
            )

    def test_timeout_includes_realtime_pacing(self) -> None:
        self.assertEqual(
            automatic_overall_timeout(
                streamed_duration_sec=13.0,
                pace_audio=True,
                receive_timeout_sec=20.0,
            ),
            43.0,
        )
        self.assertEqual(
            automatic_overall_timeout(
                streamed_duration_sec=13.0,
                pace_audio=False,
                receive_timeout_sec=5.0,
            ),
            30.0,
        )


if __name__ == "__main__":
    unittest.main()
