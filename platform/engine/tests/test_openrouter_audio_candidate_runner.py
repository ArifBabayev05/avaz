from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.run_openrouter_audio_candidate import (
    _apply_candidate_health_gate,
    _completed_result,
    _enforce_text_only_evaluation_contract,
    _load_cached_result,
    _sanitize_error_text,
    _tasks,
    _transcribe_with_retry,
)


class OpenRouterAudioCandidateRunnerTests(unittest.TestCase):
    def test_tasks_require_source_id_to_match_audio_content(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packet = Path(raw)
            audio = packet / "audio.wav"
            audio.write_bytes(b"derived-audio")
            source_id = hashlib.sha256(audio.read_bytes()).hexdigest()[:16]
            manifest = {
                "calls": [
                    {
                        "call_id": "call_01",
                        "source_id": source_id,
                        "audio_file": audio.name,
                        "audio_duration_sec": 1.0,
                        "preprocessing_provenance": {
                            "reference_source_id": "reference-source"
                        },
                    }
                ]
            }
            (packet / "tasks.json").write_text(json.dumps(manifest))

            task = _tasks(packet, None, None)[0]

            self.assertEqual(task["source_id"], source_id)
            self.assertEqual(
                task["preprocessing_provenance"]["reference_source_id"],
                "reference-source",
            )

            manifest["calls"][0]["source_id"] = "0" * 16
            (packet / "tasks.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "does not match"):
                _tasks(packet, None, None)

    def test_empty_content_is_retried(self) -> None:
        calls = 0

        def transient(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError("OpenRouter audio response has no transcript text")
            return {"usage": {}}, "salam", 0.1

        with mock.patch(
            "scripts.run_openrouter_audio_candidate.transcribe",
            side_effect=transient,
        ):
            result = _transcribe_with_retry(
                attempts=3,
                backoff_sec=0,
                audio_path=Path("input.wav"),
                model="model",
                api_key="secret",
            )

        self.assertEqual(calls, 2)
        self.assertEqual(result[1], "salam")

    def test_completed_result_uses_normalized_word_count(self) -> None:
        task = {
            "call_id": "call_01",
            "source_id": "source-a",
            "audio_duration_sec": 10.0,
        }
        result = _completed_result(
            task=task,
            model="model-a",
            text="Salam, 055-123!",
            elapsed_sec=2.0,
            usage={"cost": 0.01},
            role_aware=False,
            domain_terms=["Kontakt Home"],
        )
        self.assertEqual(result["word_count"], 3)
        self.assertEqual(result["real_time_factor"], 0.2)
        self.assertEqual(result["reported_cost"], 0.01)
        self.assertEqual(result["domain_context_terms"], ["Kontakt Home"])
        self.assertFalse(result["evaluation_capabilities"]["time_alignment"])
        self.assertFalse(result["evaluation_capabilities"]["diarization"])

    def test_excessive_transcript_density_fails_closed(self) -> None:
        task = {
            "call_id": "call_01",
            "source_id": "source-a",
            "audio_duration_sec": 10.0,
        }
        result = _completed_result(
            task=task,
            model="model-a",
            text=" ".join(["söz"] * 61),
            elapsed_sec=2.0,
            usage={"cost": 0.01},
            role_aware=False,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["observed_word_count"], 61)
        self.assertEqual(result["word_count"], 0)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["transcript"]["segments"], [])
        self.assertEqual(result["reported_cost"], 0.01)
        self.assertEqual(
            result["health_gate"]["reason"], "excessive_transcript_density"
        )

    def test_legacy_result_evaluation_contract_is_migrated_once(self) -> None:
        result = {"status": "completed", "role_aware": True}

        self.assertTrue(_enforce_text_only_evaluation_contract(result))
        self.assertTrue(result["evaluation_capabilities"]["segment_roles"])
        self.assertFalse(result["evaluation_capabilities"]["time_alignment"])
        self.assertFalse(_enforce_text_only_evaluation_contract(result))

    def test_health_gate_leaves_plausible_result_unchanged(self) -> None:
        result = {
            "status": "completed",
            "audio_duration_sec": 10.0,
            "word_count": 60,
        }

        self.assertIs(_apply_candidate_health_gate(result), result)

    def test_error_sanitizer_redacts_sensitive_fields(self) -> None:
        error = (
            'HTTP 403: {"user_id":"user-sensitive",'
            '"api_key":"secret","message":"age confirmation required"}'
        )

        sanitized = _sanitize_error_text(error)

        self.assertNotIn("user-sensitive", sanitized)
        self.assertNotIn("secret", sanitized)
        self.assertIn('"user_id":"[redacted]"', sanitized)

    def test_cache_requires_exact_source_call_model_and_completed_text(self) -> None:
        task = {"call_id": "call_01", "source_id": "source-a"}
        payload = {
            **task,
            "model": "model-a",
            "status": "completed",
            "text": "salam",
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = _load_cached_result(
                path,
                task=task,
                model="model-a",
                role_aware=False,
                domain_terms=[],
            )
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["text"], payload["text"])
            self.assertFalse(
                loaded["evaluation_capabilities"]["time_alignment"]
            )
            for changed in (
                {**payload, "source_id": "source-b"},
                {**payload, "call_id": "call_02"},
                {**payload, "model": "model-b"},
                {**payload, "status": "failed"},
                {**payload, "text": ""},
            ):
                path.write_text(json.dumps(changed), encoding="utf-8")
                self.assertIsNone(
                    _load_cached_result(
                        path,
                        task=task,
                        model="model-a",
                        role_aware=False,
                        domain_terms=[],
                    )
                )

            path.write_text(
                json.dumps({**payload, "domain_context_terms": ["Kontakt Home"]}),
                encoding="utf-8",
            )
            self.assertIsNone(
                _load_cached_result(
                    path,
                    task=task,
                    model="model-a",
                    role_aware=False,
                    domain_terms=[],
                )
            )


if __name__ == "__main__":
    unittest.main()
