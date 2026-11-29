from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.run_gigaam_candidate import _cached, _runtime, _tasks


class GigaAMCandidateRunnerTests(unittest.TestCase):
    def test_runtime_prefers_cuda_then_mps(self) -> None:
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=lambda: True)
            ),
        )
        self.assertEqual(_runtime(torch, "auto"), "mps")

    def test_tasks_validate_call_ids_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packet = Path(raw)
            (packet / "clip.wav").write_bytes(b"wave")
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source-01",
                                "audio_file": "clip.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            rows = _tasks(packet, calls={"call_01"}, limit=None)

            self.assertEqual(rows[0]["call_id"], "call_01")
            self.assertEqual(
                rows[0]["resolved_audio_path"], str((packet / "clip.wav").resolve())
            )
            with self.assertRaisesRegex(ValueError, "Unknown packet calls"):
                _tasks(packet, calls={"call_02"}, limit=None)

    def test_cache_requires_source_and_pinned_revision(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "call_01.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "call_id": "call_01",
                        "source_id": "source-01",
                        "model": "ai-sage/GigaAM-Multilingual",
                        "model_revision": "commit-a",
                        "text": "salam",
                    }
                ),
                encoding="utf-8",
            )

            self.assertIsNotNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    repository="ai-sage/GigaAM-Multilingual",
                    revision="commit-a",
                )
            )
            self.assertIsNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    repository="ai-sage/GigaAM-Multilingual",
                    revision="commit-b",
                )
            )

            cached = json.loads(path.read_text(encoding="utf-8"))
            cached["text"] = ""
            path.write_text(json.dumps(cached), encoding="utf-8")
            self.assertIsNotNone(
                _cached(
                    path,
                    call_id="call_01",
                    source_id="source-01",
                    repository="ai-sage/GigaAM-Multilingual",
                    revision="commit-a",
                )
            )


if __name__ == "__main__":
    unittest.main()
