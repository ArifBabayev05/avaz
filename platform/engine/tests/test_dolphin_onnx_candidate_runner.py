from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_dolphin_onnx_candidate import (
    RUNNER_VERSION,
    _cached,
    _source_id,
    _tasks,
)


class DolphinOnnxCandidateRunnerTests(unittest.TestCase):
    def test_tasks_verify_source_id_and_requested_calls(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packet = Path(raw)
            audio = packet / "clip.wav"
            audio.write_bytes(b"source-audio")
            manifest = {
                "calls": [
                    {
                        "call_id": "call_01",
                        "source_id": "wrong-source",
                        "audio_file": "clip.wav",
                        "audio_duration_sec": 1.25,
                    }
                ]
            }
            (packet / "tasks.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                _tasks(packet, {"call_01"})

            manifest["calls"][0]["source_id"] = _source_id(audio)
            (packet / "tasks.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            task = _tasks(packet, {"call_01"})[0]
            self.assertEqual(task["source_id"], _source_id(audio))
            self.assertEqual(task["duration"], 1.25)

            with self.assertRaisesRegex(ValueError, "Unknown packet calls"):
                _tasks(packet, {"call_02"})

    def test_cache_requires_every_pinned_runtime_field(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "call_01.json"
            task = {"call_id": "call_01", "source_id": "source-01"}
            payload = {
                "status": "completed",
                "call_id": "call_01",
                "source_id": "source-01",
                "model": "org/model",
                "model_revision": "model-commit",
                "runtime_revision": "runtime-commit",
                "quantization": "int8",
                "runner_version": RUNNER_VERSION,
                "text": "salam",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")

            arguments = {
                "task": task,
                "model_id": "org/model",
                "model_revision": "model-commit",
                "runtime_revision": "runtime-commit",
                "quantization": "int8",
            }
            self.assertIsNotNone(_cached(path, **arguments))

            for field, changed in (
                ("model_revision", "other-model"),
                ("runtime_revision", "other-runtime"),
                ("quantization", "fp32"),
            ):
                mismatch = dict(arguments)
                mismatch[field] = changed
                self.assertIsNone(_cached(path, **mismatch))

            payload["text"] = ""
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(_cached(path, **arguments))


if __name__ == "__main__":
    unittest.main()
