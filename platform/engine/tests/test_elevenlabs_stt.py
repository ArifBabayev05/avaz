from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from azcall.elevenlabs_stt import (
    ELEVENLABS_TLS_CONTEXT,
    _validate_keyterms,
    add_result_to_review_packet,
    encode_multipart,
    normalize_response,
    run_packet,
    transcribe,
)


def _silent_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * 8000)


class ElevenLabsSttTests(unittest.TestCase):
    @staticmethod
    def _provider_response() -> dict:
        return {"text": "salam", "words": []}

    def test_encodes_required_multipart_fields_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            body, content_type = encode_multipart(
                fields={"model_id": "scribe_v2", "diarize": "true"},
                audio_path=audio,
            )
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'name="model_id"', body)
        self.assertIn(b"scribe_v2", body)
        self.assertIn(b'filename="sample.wav"', body)

    def test_encodes_repeated_keyterm_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            body, _ = encode_multipart(
                fields={"model_id": "scribe_v2", "keyterms": ["Kontakt", "ödəniş"]},
                audio_path=audio,
            )
        self.assertEqual(body.count(b'name="keyterms"'), 2)
        self.assertIn("ödəniş".encode(), body)

    def test_validates_and_deduplicates_keyterms(self) -> None:
        self.assertEqual(
            _validate_keyterms([" Kontakt ", "kontakt", "hesab nömrəsi"]),
            ["Kontakt", "hesab nömrəsi"],
        )
        with self.assertRaisesRegex(ValueError, "unsupported character"):
            _validate_keyterms(["hesab[nömrəsi]"])

    def test_transcribe_uses_explicit_tls_context(self) -> None:
        response = Mock()
        response.read.return_value = json.dumps(self._provider_response()).encode()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with patch(
                "azcall.elevenlabs_stt.urllib.request.urlopen",
                return_value=response,
            ) as request:
                result, _elapsed = transcribe(
                    audio_path=audio,
                    api_key="secret",
                    diarize=False,
                    diarization_threshold=None,
                    detect_speaker_roles=False,
                )
        self.assertEqual(result["text"], "salam")
        self.assertIs(request.call_args.kwargs["context"], ELEVENLABS_TLS_CONTEXT)

    def test_transcribe_retries_transient_transport_error(self) -> None:
        response = Mock()
        response.read.return_value = json.dumps(self._provider_response()).encode()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            with (
                patch(
                    "azcall.elevenlabs_stt.urllib.request.urlopen",
                    side_effect=[urllib.error.URLError("temporary"), response],
                ) as request,
                patch("azcall.elevenlabs_stt.time.sleep") as sleep,
            ):
                result, _elapsed = transcribe(
                    audio_path=audio,
                    api_key="secret",
                    diarize=False,
                    diarization_threshold=None,
                    detect_speaker_roles=False,
                    retry_delay_sec=0.01,
                )
        self.assertEqual(result["text"], "salam")
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(0.01)

    def test_normalizes_native_agent_and_customer_roles(self) -> None:
        response = {
            "language_code": "aze",
            "language_probability": 0.99,
            "text": "Salam Buyurun",
            "words": [
                {
                    "type": "word",
                    "text": "Salam",
                    "start": 0.1,
                    "end": 0.4,
                    "speaker_id": "customer",
                    "logprob": -0.1,
                },
                {
                    "type": "word",
                    "text": "Buyurun",
                    "start": 0.5,
                    "end": 0.9,
                    "speaker_id": "agent",
                    "logprob": -0.2,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=response,
                audio_path=audio,
                elapsed_sec=0.2,
            )
        self.assertFalse(result["role_identity"]["verified"])
        self.assertTrue(result["role_identity"]["provider_native_labels_returned"])
        self.assertEqual(
            result["summary"]["role_word_counts"],
            {"operator": 1, "customer": 1, "unknown": 0},
        )
        self.assertEqual(
            [segment["role"] for segment in result["transcript"]["segments"]],
            ["customer", "operator"],
        )

    def test_generic_speakers_are_not_promoted_to_business_roles(self) -> None:
        response = {
            "language_code": "aze",
            "text": "Salam",
            "words": [
                {
                    "type": "word",
                    "text": "Salam",
                    "start": 0.1,
                    "end": 0.4,
                    "speaker_id": "speaker_0",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=response,
                audio_path=audio,
                elapsed_sec=0.2,
            )
        self.assertFalse(result["role_identity"]["verified"])
        self.assertFalse(result["role_identity"]["provider_native_labels_returned"])
        self.assertEqual(result["transcript"]["segments"][0]["role"], "unknown")

    def test_single_sided_clip_preserves_native_business_role(self) -> None:
        response = {
            "language_code": "aze",
            "text": "Buyurun",
            "words": [
                {
                    "type": "word",
                    "text": "Buyurun",
                    "start": 0.1,
                    "end": 0.4,
                    "speaker_id": "agent",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            _silent_wav(audio)
            result = normalize_response(
                response=response,
                audio_path=audio,
                elapsed_sec=0.2,
            )
        self.assertTrue(result["role_identity"]["provider_native_labels_returned"])
        self.assertTrue(result["role_identity"]["all_words_have_native_roles"])
        self.assertEqual(result["role_identity"]["native_role_word_coverage"], 1.0)
        self.assertEqual(result["transcript"]["segments"][0]["role"], "operator")

    def test_threshold_requires_automatic_speaker_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "automatic speaker count"):
            transcribe(
                audio_path="not-read.wav",
                api_key="unused",
                num_speakers=2,
                diarization_threshold=0.16,
            )

    def test_text_only_mode_rejects_role_detection(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires diarization"):
            transcribe(
                audio_path="not-read.wav",
                api_key="unused",
                diarize=False,
                num_speakers=None,
                detect_speaker_roles=True,
            )

    def test_threshold_range_is_validated_before_reading_audio(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0.1 and 0.4"):
            transcribe(
                audio_path="not-read.wav",
                api_key="unused",
                num_speakers=None,
                diarization_threshold=0.09,
            )

    def test_exports_verified_role_segments_to_private_review_packet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            packet.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "private": True,
                        "model_names": ["local"],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source",
                                "candidates": {"local": []},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result_path = root / "result.json"
            result_path.write_text(
                json.dumps(
                    {
                        "provider": "elevenlabs",
                        "source_id": "source",
                        "role_identity": {
                            "verified": True,
                            "source": "provider_native_role",
                        },
                        "transcript": {
                            "segments": [
                                {
                                    "start": 0.1,
                                    "end": 0.5,
                                    "role": "operator",
                                    "text": "Salam",
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            exported = add_result_to_review_packet(
                result_path=result_path,
                packet_dir=packet,
                call_id="call_01",
            )
            manifest = json.loads(
                (packet / "tasks.json").read_text(encoding="utf-8")
            )
        self.assertEqual(exported["segment_count"], 1)
        self.assertEqual(
            manifest["calls"][0]["candidates"][exported["label"]][0]["role"],
            "operator",
        )

    def test_packet_runner_reuses_source_checked_cached_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            output = root / "output"
            (packet / "audio").mkdir(parents=True)
            output.mkdir()
            calls = []
            for index in (1, 2):
                call_id = f"call_{index:02d}"
                (packet / "audio" / f"{call_id}.wav").write_bytes(b"cached")
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": f"source-{index}",
                        "audio_file": f"audio/{call_id}.wav",
                    }
                )
                (output / f"{call_id}.json").write_text(
                    json.dumps(
                        {
                            "source_id": f"source-{index}",
                            "summary": {
                                "status": "completed",
                                "word_count": 10,
                                "role_word_counts": {
                                    "operator": 5,
                                    "customer": 5,
                                    "unknown": 0,
                                },
                            },
                            "role_identity": {
                                "verified": False,
                                "provider_native_labels_returned": True,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )
            summary = run_packet(
                packet_dir=packet,
                output_dir=output,
                api_key="unused-for-cache",
            )
        self.assertEqual(summary["call_count"], 2)
        self.assertEqual(summary["provider_native_role_calls"], 2)
        self.assertEqual(summary["word_count"], 20)


if __name__ == "__main__":
    unittest.main()
