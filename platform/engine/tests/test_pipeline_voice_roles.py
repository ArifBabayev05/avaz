from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from azcall.models import (
    AudioProfile,
    DiarizationResult,
    QualityReport,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.pipeline import AzCallPipeline, PipelineConfig
from azcall.voice_roles import VoiceRoleMatch, VoiceRoleThresholds


class FakeInspector:
    def inspect(self, path: Path) -> AudioProfile:
        return AudioProfile(
            str(path), 1, 8000, 16, 2.0, -1.0, -20.0, 0.0,
            1.8, 90.0, -18.0, -55.0, 37.0, "pcm_s16le", "wav",
        )


class FakeDiarizer:
    def process(self, path: Path) -> DiarizationResult:
        return DiarizationResult(
            16000,
            [SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(1.0, 2.0, 1)],
            {0: 1.0, 1: 1.0},
            [],
            0.0,
        )


class FakeStereoDiarizer(FakeDiarizer):
    def process(self, path: Path) -> DiarizationResult:
        result = super().process(path)
        result.strategy = "stereo_channels"
        return result


class FakeTranscriber:
    def primary(self, *args, **kwargs) -> TranscriptPass:
        words = [
            Word(0.1, 0.5, " Buyurun", 0.95),
            Word(1.1, 1.5, " Salam", 0.95),
        ]
        return TranscriptPass(
            "primary",
            "fake",
            "az",
            1.0,
            2.0,
            1.8,
            0.1,
            [TranscriptSegment(0.1, 1.5, "Buyurun Salam", words=words)],
        )


class FakeGate:
    def evaluate(self, transcript: TranscriptPass, **kwargs) -> QualityReport:
        return QualityReport(
            "accepted",
            0.95,
            {
                "word_count": 2,
                "mean_word_probability": 0.95,
                "low_confidence_word_ratio": 0.0,
                "repetition": {"max_count": 0, "duplicate_ratio": 0.0},
            },
            [],
        )


class PipelineVoiceRoleTests(unittest.TestCase):
    @staticmethod
    def _pipeline(match: VoiceRoleMatch) -> AzCallPipeline:
        pipeline = AzCallPipeline.__new__(AzCallPipeline)
        pipeline.config = PipelineConfig("seg.onnx", "embed.onnx")
        pipeline.inspector = FakeInspector()
        pipeline.diarizer = FakeDiarizer()
        pipeline.transcriber = FakeTranscriber()
        pipeline.quality_gate = FakeGate()
        pipeline._voice_embedder = None
        pipeline._operator_voice_match = (  # type: ignore[method-assign]
            lambda *args, **kwargs: match
        )
        return pipeline

    @staticmethod
    def _match(decision: str) -> VoiceRoleMatch:
        reasons = () if decision == "accepted" else ("LOW_VOICE_MARGIN",)
        return VoiceRoleMatch(
            decision,
            1,
            reasons,
            {0: 0.1, 1: 0.9 if decision == "accepted" else 0.16},
            0.8 if decision == "accepted" else 0.06,
            VoiceRoleThresholds(),
        )

    def _run(self, decision: str):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            enrollment = Path(directory) / "enrollment.wav"
            audio.write_bytes(b"call")
            enrollment.write_bytes(b"voice")
            return self._pipeline(self._match(decision)).process(
                audio,
                operator_name="Test Operator",
                operator_enrollment_path=enrollment,
            )

    def test_accepted_voiceprint_overrides_lexical_role(self) -> None:
        result = self._run("accepted")
        self.assertEqual(result.role_mapping, {0: "customer", 1: "operator"})
        self.assertEqual(result.transcript.words[1].role, "Test Operator")
        self.assertEqual(result.attempts[0]["role_source"], "operator_voiceprint")
        self.assertFalse(
            result.attempts[0]["operator_voice_match"]["contains_embedding"]
        )

    def test_rejected_voiceprint_fails_closed_without_role_override(self) -> None:
        result = self._run("review_required")
        self.assertEqual(result.role_mapping, {0: "speaker_0", 1: "speaker_1"})
        self.assertEqual(result.quality.decision, "review_required")
        self.assertIn(
            "OPERATOR_VOICE_MISMATCH",
            [finding.code for finding in result.quality.findings],
        )
        self.assertIn(
            "ROLE_IDENTITY_UNVERIFIED",
            [finding.code for finding in result.quality.findings],
        )
        self.assertEqual(result.attempts[0]["role_source"], "unverified")

    def test_unverified_lexical_roles_are_not_emitted_as_fact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"call")
            result = self._pipeline(self._match("accepted")).process(audio)
        self.assertEqual(result.role_mapping, {0: "speaker_0", 1: "speaker_1"})
        self.assertEqual([word.role for word in result.transcript.words], [
            "speaker_0",
            "speaker_1",
        ])
        self.assertEqual(result.role_confidence, 0.0)

    def test_operator_channel_requires_true_stereo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"call")
            with self.assertRaisesRegex(ValueError, "true separated stereo"):
                self._pipeline(self._match("accepted")).process(
                    audio, operator_channel=0
                )

    def test_operator_channel_is_authoritative_for_true_stereo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"call")
            pipeline = self._pipeline(self._match("accepted"))
            pipeline.diarizer = FakeStereoDiarizer()
            result = pipeline.process(
                audio,
                operator_name="Test Operator",
                operator_channel=1,
            )
        self.assertEqual(result.role_mapping, {0: "customer", 1: "operator"})
        self.assertEqual(result.transcript.words[1].role, "Test Operator")
        self.assertEqual(result.role_confidence, 1.0)
        self.assertEqual(result.attempts[0]["role_source"], "pbx_channel")

    def test_channel_and_voiceprint_identity_are_mutually_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"call")
            with self.assertRaisesRegex(ValueError, "either operator_channel"):
                self._pipeline(self._match("accepted")).process(
                    audio,
                    operator_channel=0,
                    operator_voiceprint=np.array([1.0, 0.0]),
                )

    def test_enrollment_requires_explicit_operator_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            enrollment = Path(directory) / "enrollment.wav"
            audio.write_bytes(b"call")
            enrollment.write_bytes(b"voice")
            with self.assertRaisesRegex(ValueError, "operator_name"):
                self._pipeline(self._match("accepted")).process(
                    audio, operator_enrollment_path=enrollment
                )

    def test_registry_voiceprint_does_not_require_operator_display_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"call")
            result = self._pipeline(self._match("accepted")).process(
                audio, operator_voiceprint=np.array([1.0, 0.0])
            )
        self.assertEqual(result.role_mapping, {0: "customer", 1: "operator"})
        self.assertEqual(result.transcript.words[1].role, "operator")

    def test_audio_and_registry_enrollment_are_mutually_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            enrollment = Path(directory) / "enrollment.wav"
            audio.write_bytes(b"call")
            enrollment.write_bytes(b"voice")
            with self.assertRaisesRegex(ValueError, "either"):
                self._pipeline(self._match("accepted")).process(
                    audio,
                    operator_name="Test Operator",
                    operator_enrollment_path=enrollment,
                    operator_voiceprint=np.array([1.0, 0.0]),
                )


if __name__ == "__main__":
    unittest.main()
