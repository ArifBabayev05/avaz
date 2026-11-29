from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from azcall.openrouter_stt import (
    add_results_to_review_packet,
    analyze_results,
    discover_models,
    load_completed_result,
    load_env_value,
    transcribe,
)


class OpenRouterSttTests(unittest.TestCase):
    def test_discovery_uses_explicit_trusted_tls_context(self) -> None:
        captured: dict = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args) -> None:
                return None

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "data": [
                            {
                                "id": "vendor/model",
                                "architecture": {
                                    "input_modalities": ["audio"],
                                    "output_modalities": ["transcription"],
                                },
                            }
                        ]
                    }
                ).encode("utf-8")

        def fake_urlopen(_request, **kwargs):
            captured.update(kwargs)
            return Response()

        from unittest.mock import patch

        with patch("azcall.openrouter_stt.urllib.request.urlopen", fake_urlopen):
            models = discover_models(timeout_sec=12)

        self.assertEqual(models[0]["id"], "vendor/model")
        self.assertEqual(captured["timeout"], 12)
        self.assertIsNotNone(captured["context"])

    def test_transcribe_forwards_structured_provider_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "test.wav"
            audio.write_bytes(b"RIFF-test")
            captured: dict = {}

            class Response:
                ok = True

                @staticmethod
                def json() -> dict:
                    return {"text": "salam", "words": []}

            def fake_post(*_args, **kwargs):
                captured.update(kwargs["json"])
                return Response()

            from unittest.mock import patch

            with patch("azcall.openrouter_stt.requests.post", fake_post):
                transcribe(
                    audio_path=audio,
                    model="x-ai/grok-stt-1.0",
                    api_key="secret",
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                    provider_options={"xai": {"diarize": True}},
                )

        self.assertEqual(captured["response_format"], "verbose_json")
        self.assertEqual(captured["timestamp_granularities"], ["word"])
        self.assertEqual(
            captured["provider"], {"options": {"xai": {"diarize": True}}}
        )

    def test_loads_key_from_private_env_without_logging_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "# private\nOPENROUTER_API_KEY='secret-test-value'\n",
                encoding="utf-8",
            )
            value = load_env_value("OPENROUTER_API_KEY", env_file)
        self.assertEqual(value, "secret-test-value")

    def test_missing_env_file_returns_none(self) -> None:
        self.assertIsNone(load_env_value("OPENROUTER_API_KEY", "missing.env"))

    def test_last_non_empty_duplicate_env_value_wins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "SONIOX_API_KEY=\n"
                "SONIOX_API_KEY='configured-value'\n"
                "SONIOX_API_KEY=\n",
                encoding="utf-8",
            )

            value = load_env_value("SONIOX_API_KEY", env_file)

        self.assertEqual(value, "configured-value")

    def test_only_completed_results_are_cacheable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps({"summary": {"status": "failed"}}), encoding="utf-8"
            )
            self.assertIsNone(load_completed_result(path))
            path.write_text(
                json.dumps({"summary": {"status": "completed"}}), encoding="utf-8"
            )
            self.assertEqual(
                load_completed_result(path), {"summary": {"status": "completed"}}
            )

    def test_cache_reuse_requires_source_model_and_language_match(self) -> None:
        stored = {
            "source_id": "source-a",
            "model": "vendor/model-a",
            "language_hint": "az",
            "summary": {"status": "completed"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(stored), encoding="utf-8")
            self.assertEqual(
                load_completed_result(
                    path,
                    source_id="source-a",
                    model="vendor/model-a",
                    language_hint="az",
                ),
                stored,
            )
            self.assertIsNone(
                load_completed_result(
                    path,
                    source_id="source-b",
                    model="vendor/model-a",
                    language_hint="az",
                )
            )
            self.assertIsNone(
                load_completed_result(
                    path,
                    source_id="source-a",
                    model="vendor/model-a",
                    language_hint="auto",
                )
            )

    def test_cache_can_require_an_explicit_absent_language_hint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            stored = {
                "language_hint": None,
                "summary": {"status": "completed"},
            }
            path.write_text(json.dumps(stored), encoding="utf-8")

            self.assertEqual(load_completed_result(path, language_hint=None), stored)
            stored["language_hint"] = "az"
            path.write_text(json.dumps(stored), encoding="utf-8")
            self.assertIsNone(load_completed_result(path, language_hint=None))

    def test_adds_only_completed_matching_results_to_review_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            packet = root / "packet"
            results.mkdir()
            packet.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "private": True,
                        "model_names": ["local"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "same-source",
                                "audio_duration_sec": 10.0,
                                "candidates": {"local": []},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (results / "good.json").write_text(
                json.dumps(
                    {
                        "source_id": "same-source",
                        "model": "vendor/model",
                        "summary": {"status": "completed"},
                        "transcript": {
                            "segments": [
                                {"start": 0, "end": 10, "text": "Salam"}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (results / "failed.json").write_text(
                json.dumps(
                    {
                        "model": "vendor/failed",
                        "summary": {"status": "failed"},
                    }
                ),
                encoding="utf-8",
            )
            result = add_results_to_review_packet(
                results_dir=results,
                packet_dir=packet,
                call_id="call_01",
            )
            manifest = json.loads(
                (packet / "tasks.json").read_text(encoding="utf-8")
            )
        self.assertEqual(result["model_count"], 1)
        self.assertEqual(
            manifest["calls"][0]["candidates"]["OpenRouter / vendor/model"],
            [{"start": 0.0, "end": 10.0, "role": "unknown", "text": "Salam"}],
        )

    def test_analysis_flags_severe_underrun_without_calling_it_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            packet = root / "packet"
            results.mkdir()
            packet.mkdir()
            local_text = "salam bu normal uzunluqda test metnidir"
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source",
                                "candidates": {
                                    "local": [
                                        {"text": local_text, "start": 0, "end": 1}
                                    ]
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for index, text in enumerate(
                [local_text, local_text + " ve davam edir", "salam"]
            ):
                (results / f"model-{index}.json").write_text(
                    json.dumps(
                        {
                            "model": f"model-{index}",
                            "summary": {"status": "completed"},
                            "transcript": {
                                "segments": [{"start": 0, "end": 1, "text": text}]
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            report = analyze_results(
                results_dir=results,
                packet_dir=packet,
                call_id="call_01",
            )
        short = next(row for row in report["models"] if row["model"] == "model-2")
        self.assertIn("TRANSCRIPT_UNDERRUN", short["findings"])
        self.assertEqual(
            report["accuracy_status"], "consensus_proxy_only_requires_human_gold"
        )


if __name__ == "__main__":
    unittest.main()
