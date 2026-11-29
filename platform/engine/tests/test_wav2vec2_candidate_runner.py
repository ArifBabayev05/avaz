from __future__ import annotations

import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

from scripts.run_wav2vec2_ctc_candidate import (
    _cached,
    _read_16khz_mono,
    _runtime,
    _source_id,
    _tasks,
)


class Wav2Vec2CandidateRunnerTests(unittest.TestCase):
    def test_audio_reader_uses_project_decoder_and_resamples_to_16khz(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "telephony.wav"
            samples = [1000, -1000] * 400
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(8000)
                output.writeframes(struct.pack(f"<{len(samples)}h", *samples))

            audio = _read_16khz_mono(path)

            self.assertEqual(audio.dtype.name, "float32")
            self.assertEqual(len(audio), 1600)
            self.assertLessEqual(float(abs(audio).max()), 1.0)

    def test_runtime_prefers_cuda_then_mps(self) -> None:
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=lambda: True)
            ),
        )

        self.assertEqual(_runtime(torch, "auto"), "mps")

    def test_tasks_reject_manifest_source_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packet = Path(raw)
            audio = packet / "clip.wav"
            audio.write_bytes(b"wave")
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "wrong-source",
                                "audio_file": "clip.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                _tasks(packet, {"call_01"})

            manifest = json.loads(
                (packet / "tasks.json").read_text(encoding="utf-8")
            )
            manifest["calls"][0]["source_id"] = _source_id(audio)
            (packet / "tasks.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertEqual(_tasks(packet, {"call_01"})[0]["source_id"], _source_id(audio))

    def test_cache_requires_pinned_revision_and_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "call_01.json"
            payload = {
                "status": "completed",
                "call_id": "call_01",
                "source_id": "source-01",
                "model": "org/model",
                "model_revision": "commit-a",
                "adapter_source_id": None,
                "text": "salam",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")

            self.assertIsNotNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    model_id="org/model",
                    model_revision="commit-a",
                    adapter_source_id=None,
                )
            )
            self.assertIsNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    model_id="org/model",
                    model_revision="commit-b",
                    adapter_source_id=None,
                )
            )
            self.assertIsNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    model_id="org/model",
                    model_revision="commit-a",
                    adapter_source_id="adapter-a",
                )
            )


if __name__ == "__main__":
    unittest.main()
