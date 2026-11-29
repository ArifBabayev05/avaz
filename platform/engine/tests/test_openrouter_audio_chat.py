from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from azcall.openrouter_audio_chat import (
    ProviderContentFilteredError,
    build_payload,
    discover_audio_models,
    extract_response_text,
    normalize_domain_terms,
    parse_role_aware_response,
)


class OpenRouterAudioChatTests(unittest.TestCase):
    def test_audio_model_discovery_uses_explicit_tls_context(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self) -> bytes:
                return json.dumps({"data": []}).encode("utf-8")

        with patch(
            "azcall.openrouter_audio_chat.urllib.request.urlopen",
            return_value=Response(),
        ) as urlopen:
            self.assertEqual(discover_audio_models(timeout_sec=7.0), [])

        self.assertEqual(urlopen.call_args.kwargs["timeout"], 7.0)
        self.assertIsNotNone(urlopen.call_args.kwargs["context"])

    def test_build_payload_uses_raw_base64_audio_and_text_only_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"RIFF-test-audio")
            payload = build_payload(
                audio_path=audio,
                model="vendor/audio-model",
                max_tokens=2048,
            )

        self.assertEqual(payload["model"], "vendor/audio-model")
        self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(payload["top_p"], 1)
        content = payload["messages"][1]["content"]
        self.assertEqual(content[1]["type"], "input_audio")
        self.assertEqual(content[1]["input_audio"]["format"], "wav")
        self.assertEqual(
            base64.b64decode(content[1]["input_audio"]["data"]),
            b"RIFF-test-audio",
        )
        self.assertIn("only the transcript", content[0]["text"].lower())

    def test_extracts_string_response_content(self) -> None:
        body = {"choices": [{"message": {"content": "  Salam, buyurun. "}}]}
        self.assertEqual(extract_response_text(body), "Salam, buyurun.")

    def test_role_aware_payload_enforces_segment_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"RIFF-test-audio")
            payload = build_payload(
                audio_path=audio,
                model="vendor/audio-model",
                role_aware=True,
            )

        response_format = payload["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        schema = response_format["json_schema"]
        self.assertTrue(schema["strict"])
        segment = schema["schema"]["properties"]["segments"]["items"]
        self.assertEqual(segment["required"], ["role", "text", "overlap"])
        self.assertEqual(payload["plugins"], [{"id": "response-healing"}])

    def test_domain_context_is_opt_in_and_warns_against_insertion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"RIFF-test-audio")
            baseline = build_payload(audio_path=audio, model="vendor/audio-model")
            contextual = build_payload(
                audio_path=audio,
                model="vendor/audio-model",
                domain_terms=["Kontakt Home", "Kapital Bank"],
            )

        baseline_prompt = baseline["messages"][1]["content"][0]["text"]
        context_prompt = contextual["messages"][1]["content"][0]["text"]
        self.assertNotIn("Possible domain terms", baseline_prompt)
        self.assertIn("Kontakt Home, Kapital Bank", context_prompt)
        self.assertIn("never insert a term", context_prompt)

    def test_domain_terms_are_bounded_and_az_case_deduplicated(self) -> None:
        self.assertEqual(
            normalize_domain_terms([" iPhone ", "İPHONE", "Kapital   Bank"]),
            ["iPhone", "Kapital Bank"],
        )
        with self.assertRaisesRegex(ValueError, "at most 80"):
            normalize_domain_terms(["x" * 81])
        with self.assertRaisesRegex(ValueError, "more than 30"):
            normalize_domain_terms([f"term-{index}" for index in range(31)])

    def test_candidate_assisted_payload_keeps_audio_as_source_of_truth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"RIFF-test-audio")
            payload = build_payload(
                audio_path=audio,
                model="vendor/audio-model",
                role_aware=True,
                candidate_transcripts=[
                    {"model": "draft-a", "text": "Salam buyurun"},
                    {"model": "draft-b", "text": "Salam buyur"},
                ],
            )

        system = payload["messages"][0]["content"]
        prompt = payload["messages"][1]["content"][0]["text"]
        self.assertIn("Listen to the audio independently", system)
        self.assertIn("DRAFT 1 (draft-a)", prompt)
        self.assertIn("Salam buyur", prompt)
        self.assertEqual(payload["response_format"]["type"], "json_schema")

    def test_candidate_assistance_requires_role_aware_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"RIFF-test-audio")
            with self.assertRaisesRegex(ValueError, "must be role-aware"):
                build_payload(
                    audio_path=audio,
                    model="vendor/audio-model",
                    candidate_transcripts=[{"model": "draft", "text": "Salam"}],
                )

    def test_extracts_content_parts_response(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "output_text", "text": "Salam"},
                            {"type": "text", "text": "Buyurun"},
                        ]
                    }
                }
            ]
        }
        self.assertEqual(extract_response_text(body), "Salam\nBuyurun")

    def test_rejects_empty_response(self) -> None:
        with self.assertRaisesRegex(ValueError, "no transcript text"):
            extract_response_text({"choices": [{"message": {"content": []}}]})

    def test_classifies_explicit_provider_safety_filter(self) -> None:
        with self.assertRaises(ProviderContentFilteredError):
            extract_response_text(
                {
                    "choices": [
                        {
                            "finish_reason": "content_filter",
                            "native_finish_reason": "SAFETY",
                            "message": {"content": None},
                        }
                    ]
                }
            )

    def test_parses_role_aware_json_response(self) -> None:
        segments = parse_role_aware_response(
            '```json\n{"segments":['
            '{"role":"operator","text":"Salam","overlap":true},'
            '{"role":"customer","text":"Bəli","overlap":true}'
            ']}\n```',
            duration_sec=2.0,
        )

        self.assertEqual([segment["role"] for segment in segments], ["operator", "customer"])
        self.assertTrue(all(segment["overlap"] for segment in segments))
        self.assertEqual(segments[-1]["end"], 2.0)
        self.assertEqual(segments[0]["timing_source"], "synthetic_not_for_diarization")


if __name__ == "__main__":
    unittest.main()
