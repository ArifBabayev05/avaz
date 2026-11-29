from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_qwen_asr_candidate import _load_cached_result, _runtime


class _Cuda:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available


class _Torch:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    def __init__(self, cuda_available: bool) -> None:
        self.cuda = _Cuda(cuda_available)


class QwenCandidateRunnerTests(unittest.TestCase):
    def test_matching_completed_cache_is_reused(self) -> None:
        task = {"call_id": "call_01", "source_id": "source-a"}
        payload = {
            **task,
            "model": "model-a",
            "text": "salam",
            "word_count": 1,
            "real_time_factor": 0.5,
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            cached = _load_cached_result(path, task=task, model="model-a")
            self.assertEqual(cached["text"], payload["text"])
            self.assertEqual(
                cached["transcript"],
                {"language": "aze", "text": "salam", "segments": []},
            )

    def test_cross_audio_or_empty_cache_is_not_reused(self) -> None:
        task = {"call_id": "call_01", "source_id": "source-a"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            for payload in (
                {**task, "source_id": "source-b", "model": "model-a", "text": "x"},
                {**task, "model": "model-a", "text": ""},
                {**task, "model": "model-b", "text": "x"},
            ):
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertIsNone(
                    _load_cached_result(path, task=task, model="model-a")
                )

    def test_runtime_auto_uses_safe_dtype(self) -> None:
        self.assertEqual(
            _runtime(_Torch(cuda_available=False), "auto", "auto"),
            ("cpu", "float32", "float32"),
        )
        self.assertEqual(
            _runtime(_Torch(cuda_available=True), "auto", "auto"),
            ("cuda", "bfloat16", "bfloat16"),
        )

    def test_cpu_rejects_low_precision(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires float32"):
            _runtime(_Torch(cuda_available=False), "cpu", "float16")


if __name__ == "__main__":
    unittest.main()
