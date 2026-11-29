from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from azcall.models import (
    AudioProfile,
    DiarizationResult,
    QualityFinding,
    QualityReport,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.pipeline import AzCallPipeline, PipelineConfig


class FakeInspector:
    def inspect(self, path: Path) -> AudioProfile:
        return AudioProfile(
            str(path), 1, 8000, 16, 2.0, -1.0, -20.0, 0.0,
            1.2, 60.0, -18.0, -55.0, 37.0, "pcm_s16le", "wav",
        )


class FakeDiarizer:
    def process(self, path: Path) -> DiarizationResult:
        return DiarizationResult(
            8000, [SpeakerTurn(0.0, 1.2, 0)], {0: 1.2}, [], 0.0
        )


class FakeOverlapDiarizer:
    def process(self, path: Path) -> DiarizationResult:
        return DiarizationResult(
            8000,
            [SpeakerTurn(0.0, 1.2, 0), SpeakerTurn(0.0, 1.2, 1)],
            {0: 1.2, 1: 1.2},
            [(0.0, 1.2)],
            1.2,
        )


class FakeTranscriber:
    def __init__(self) -> None:
        self.repair_calls = 0

    @staticmethod
    def _pass(name: str) -> TranscriptPass:
        word = Word(0.1, 0.5, " salam", 0.4)
        return TranscriptPass(
            name, "fake", "az", 0.99, 2.0, 1.2, 0.1,
            [TranscriptSegment(0.1, 0.5, "salam", words=[word])],
        )

    def primary(self, *args, **kwargs) -> TranscriptPass:
        return self._pass("primary")

    def selective_repair(self, *args, **kwargs) -> TranscriptPass:
        self.repair_calls += 1
        return self._pass("selective_repair")


class FakeGate:
    def __init__(self, primary_decision: str) -> None:
        self.primary_decision = primary_decision

    def evaluate(self, transcript: TranscriptPass, **kwargs) -> QualityReport:
        decision = (
            self.primary_decision if transcript.name == "primary" else "review_required"
        )
        return QualityReport(
            decision,
            0.7,
            {
                "word_count": 1,
                "mean_word_probability": 0.4,
                "low_confidence_word_ratio": 1.0,
                "repetition": {"max_count": 0, "duplicate_ratio": 0.0, "top": []},
                "uncertainty_regions": [
                    {"start": 0.0, "end": 0.8, "duration_sec": 0.8}
                ],
            },
            [],
        )


class LowConfidenceFallbackGate:
    def __init__(self, severity: str = "critical") -> None:
        self.severity = severity

    def evaluate(self, transcript: TranscriptPass, **kwargs) -> QualityReport:
        is_primary = transcript.name == "primary"
        findings = (
            [
                QualityFinding(
                    "LOW_WORD_CONFIDENCE",
                    self.severity,
                    "weak acoustic support",
                )
            ]
            if is_primary
            else []
        )
        return QualityReport(
            "review_required" if is_primary else "accepted",
            0.56 if is_primary else 0.9,
            {
                "word_count": 1,
                "mean_word_probability": 0.4 if is_primary else 0.9,
                "low_confidence_word_ratio": 1.0 if is_primary else 0.0,
                "repetition": {"max_count": 0, "duplicate_ratio": 0.0, "top": []},
                "uncertainty_regions": [],
            },
            findings,
        )


class SelectiveRepairRoutingTests(unittest.TestCase):
    @staticmethod
    def _pipeline(enabled: bool, decision: str) -> tuple[AzCallPipeline, FakeTranscriber]:
        pipeline = AzCallPipeline.__new__(AzCallPipeline)
        pipeline.config = PipelineConfig("seg.onnx", "embed.onnx", enable_selective_repair=enabled)
        pipeline.inspector = FakeInspector()
        pipeline.diarizer = FakeDiarizer()
        transcriber = FakeTranscriber()
        pipeline.transcriber = transcriber
        pipeline.quality_gate = FakeGate(decision)
        return pipeline, transcriber

    def _run(self, enabled: bool, decision: str) -> int:
        pipeline, transcriber = self._pipeline(enabled, decision)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"test-audio")
            pipeline.process(path)
        return transcriber.repair_calls

    def test_repair_is_disabled_by_default(self) -> None:
        self.assertEqual(self._run(False, "review_required"), 0)

    def test_repair_does_not_run_for_accepted_call(self) -> None:
        self.assertEqual(self._run(True, "accepted"), 0)

    def test_opt_in_repair_runs_only_for_review_call(self) -> None:
        self.assertEqual(self._run(True, "review_required"), 1)

    def test_mono_overlap_words_are_left_unassigned_and_require_review(self) -> None:
        pipeline, _ = self._pipeline(False, "accepted")
        pipeline.diarizer = FakeOverlapDiarizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"test-audio")
            result = pipeline.process(path)

        word = result.transcript.words[0]
        self.assertIsNone(word.speaker)
        self.assertIsNone(word.role)
        self.assertEqual(word.attribution, "ambiguous_overlap")
        self.assertEqual(result.quality.decision, "review_required")
        self.assertIn(
            "AMBIGUOUS_OVERLAP_ATTRIBUTION",
            [finding.code for finding in result.quality.findings],
        )
        self.assertEqual(
            result.quality.metrics["speaker_attribution"][
                "ambiguous_overlap_words"
            ],
            1,
        )


class ModelFallbackRoutingTests(unittest.TestCase):
    @staticmethod
    def _run(severity: str) -> tuple[str, list[str]]:
        pipeline = AzCallPipeline.__new__(AzCallPipeline)
        pipeline.config = PipelineConfig(
            "seg.onnx",
            "embed.onnx",
            whisper_model="domain",
            fallback_whisper_model="large-v3",
        )
        pipeline.inspector = FakeInspector()
        pipeline.diarizer = FakeDiarizer()
        primary = FakeTranscriber()
        fallback = FakeTranscriber()
        loaded: list[str] = []

        def transcriber_for(model: str):
            loaded.append(model)
            return fallback if model == "large-v3" else primary

        pipeline.transcriber = primary
        pipeline._active_whisper_model = "domain"
        pipeline._transcriber_for = transcriber_for
        pipeline.quality_gate = LowConfidenceFallbackGate(severity)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"test-audio")
            result = pipeline.process(path)
        return result.selected_pass, loaded

    def test_critical_low_confidence_uses_fallback_model(self) -> None:
        selected_pass, loaded = self._run("critical")
        self.assertEqual(selected_pass, "model_fallback")
        self.assertEqual(loaded, ["domain", "large-v3"])

    def test_warning_low_confidence_stays_on_primary_model(self) -> None:
        selected_pass, loaded = self._run("warning")
        self.assertEqual(selected_pass, "primary")
        self.assertEqual(loaded, ["domain"])


if __name__ == "__main__":
    unittest.main()
