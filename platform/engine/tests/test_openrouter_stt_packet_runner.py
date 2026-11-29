from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.run_openrouter_stt_packet import (
    _configuration,
    _load_cached_result,
    _validated_audio_path,
)


def _silent_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * 8000)


class OpenRouterSttPacketRunnerTests(unittest.TestCase):
    def test_cache_reuse_requires_exact_language_configuration(self) -> None:
        call = {"call_id": "call_01", "source_id": "source-a"}
        stored = {
            "provider": "openrouter",
            "call_id": "call_01",
            "source_id": "source-a",
            "model": "vendor/model",
            "configuration": _configuration(
                model="vendor/model",
                language="az",
            ),
            "status": "completed",
            "text": "Salam",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "call_01.json"
            path.write_text(json.dumps(stored), encoding="utf-8")
            self.assertEqual(
                _load_cached_result(
                    path,
                    call=call,
                    model="vendor/model",
                    language="az",
                ),
                stored,
            )
            self.assertIsNone(
                _load_cached_result(
                    path,
                    call=call,
                    model="vendor/model",
                    language="auto",
                )
            )

    def test_packet_audio_hash_must_match_declared_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            packet = Path(directory)
            audio = packet / "call_01.wav"
            _silent_wav(audio)
            with self.assertRaisesRegex(ValueError, "source_id"):
                _validated_audio_path(
                    packet,
                    {
                        "call_id": "call_01",
                        "source_id": "wrong-source",
                        "audio_file": audio.name,
                    },
                )


if __name__ == "__main__":
    unittest.main()
