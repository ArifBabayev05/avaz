from __future__ import annotations

import unittest

from azcall.models import (
    AudioProfile,
    DiarizationResult,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.quality import QualityGate, normalized_words, refresh_quality_score


def make_pass(text: str, probabilities: list[float] | None = None) -> TranscriptPass:
    raw_words = text.split()
    probs = probabilities or [0.92] * len(raw_words)
    words = [
        Word(
            start=index * 0.32,
            end=index * 0.32 + 0.28,
            text=f" {word}",
            probability=probs[index],
        )
        for index, word in enumerate(raw_words)
    ]
    segment = TranscriptSegment(
        start=0.0,
        end=max(1.0, len(raw_words) * 0.32),
        text=text,
        words=words,
    )
    return TranscriptPass(
        name="primary",
        model="test",
        language="az",
        language_probability=1.0,
        audio_duration_sec=segment.end,
        speech_duration_sec=segment.end,
        elapsed_sec=0.0,
        segments=[segment],
    )


class QualityGateTests(unittest.TestCase):
    def test_azerbaijani_capital_i_remains_one_normalized_word(self) -> None:
        self.assertEqual(normalized_words("İPhone IĞDIR"), ["iphone", "ığdır"])

    def setUp(self) -> None:
        self.gate = QualityGate()

    def test_accepts_plausible_azerbaijani_call(self) -> None:
        transcript = make_pass(
            "Salam buyurun müraciətinizlə bağlı məlumatı yoxlayıram "
            "zəhmət olmasa müqavilə nömrəsini bildirin"
        )
        report = self.gate.evaluate(transcript)
        self.assertEqual(report.decision, "accepted")
        self.assertEqual(report.critical_count, 0)

    def test_high_confidence_does_not_hide_repetition_hallucination(self) -> None:
        loop = "məhsul haqqında məlumat verilir " * 14
        report = self.gate.evaluate(make_pass(loop))
        self.assertEqual(report.decision, "retry_required")
        self.assertIn(
            "REPETITION_HALLUCINATION", {finding.code for finding in report.findings}
        )

    def test_prompt_leakage_is_critical(self) -> None:
        transcript = make_pass(
            "Şirkət Kontakt-dır məhsul və filial adlarını düzgün yaz salam buyurun"
        )
        report = self.gate.evaluate(transcript)
        self.assertIn("PROMPT_LEAKAGE", {finding.code for finding in report.findings})

    def test_tenant_glossary_sequence_leakage_is_detected_dynamically(self) -> None:
        transcript = make_pass(
            "salam müraciət filial əməliyyat müqavilə balans ödəniş sağ olun"
        )
        report = self.gate.evaluate(
            transcript,
            guidance_texts=(
                "Terminlər: müraciət, filial, əməliyyat, müqavilə, balans, ödəniş",
            ),
        )
        self.assertIn("PROMPT_LEAKAGE", {finding.code for finding in report.findings})

    def test_retry_failure_routes_to_review(self) -> None:
        transcript = make_pass("eyni cavab təkrar edilir " * 12)
        report = self.gate.evaluate(transcript, attempt="retry")
        self.assertEqual(report.decision, "review_required")

    def test_low_acoustic_support_is_detected(self) -> None:
        text = "bu zəng üzrə verilən məlumatın dəqiqliyi ayrıca yoxlanmalıdır"
        transcript = make_pass(text, probabilities=[0.3] * len(text.split()))
        report = self.gate.evaluate(transcript)
        self.assertIn("LOW_WORD_CONFIDENCE", {f.code for f in report.findings})
        self.assertEqual(report.decision, "review_required")

    def test_evidence_score_changes_with_this_calls_acoustic_support(self) -> None:
        text = "salam buyurun müraciət üzrə məlumat indi yoxlanılır"
        strong = self.gate.evaluate(
            make_pass(text, probabilities=[0.96] * len(text.split()))
        )
        weak = self.gate.evaluate(
            make_pass(text, probabilities=[0.58] * len(text.split()))
        )
        self.assertGreater(strong.score, weak.score)
        self.assertNotEqual(strong.score, 0.78)
        self.assertEqual(
            strong.metrics["confidence_components"]["kind"],
            "runtime_evidence_not_human_gold_accuracy",
        )

    def test_role_evidence_refines_score_without_a_fixed_review_cap(self) -> None:
        report = self.gate.evaluate(
            make_pass(
                "salam buyurun müraciət üzrə məlumat indi diqqətlə yoxlanılır",
                probabilities=[0.91] * 8,
            )
        )
        report.metrics["speaker_attribution"] = {
            "reliable_attribution_ratio": 0.83
        }
        unverified = refresh_quality_score(report, role_confidence=0.0)
        verified = refresh_quality_score(report, role_confidence=0.94)
        self.assertGreater(verified, unverified)
        self.assertNotEqual(unverified, 0.78)

    def test_near_silent_audio_is_never_silently_accepted(self) -> None:
        profile = AudioProfile(
            path="silent.wav",
            channels=1,
            sample_rate_hz=8000,
            sample_width_bits=16,
            duration_sec=20.0,
            peak_dbfs=-48.0,
            rms_dbfs=-60.0,
            clipped_sample_pct=0.0,
            vad_speech_sec=0.2,
            vad_speech_pct=1.0,
            median_speech_dbfs=-50.0,
            median_nonspeech_dbfs=-60.0,
            level_separation_db=10.0,
        )
        report = self.gate.evaluate(
            make_pass("salam buyurun"), audio_profile=profile
        )
        codes = {finding.code for finding in report.findings}
        self.assertIn("NO_RELIABLE_SPEECH", codes)
        self.assertIn("VERY_LOW_SIGNAL", codes)
        self.assertEqual(report.decision, "review_required")

    def test_near_full_scale_without_clipping_is_not_penalized(self) -> None:
        profile = AudioProfile(
            path="clean-limited.wav",
            channels=1,
            sample_rate_hz=8000,
            sample_width_bits=16,
            duration_sec=20.0,
            peak_dbfs=-0.02,
            rms_dbfs=-18.0,
            clipped_sample_pct=0.0,
            vad_speech_sec=15.0,
            vad_speech_pct=75.0,
            median_speech_dbfs=-14.0,
            median_nonspeech_dbfs=-34.0,
            level_separation_db=20.0,
        )
        report = self.gate.evaluate(
            make_pass(
                "salam buyurun müraciət üzrə məlumat indi diqqətlə yoxlanılır",
                probabilities=[0.9] * 8,
            ),
            audio_profile=profile,
        )
        self.assertGreaterEqual(
            report.metrics["confidence_components"]["audio"], 0.95
        )

    def test_high_mono_overlap_is_a_review_signal(self) -> None:
        transcript = make_pass(
            "salam buyurun müraciətinizi yoxlayıram zəhmət olmasa məlumatı bildirin"
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 4.0, 0), SpeakerTurn(3.0, 7.0, 1)],
            speaker_durations_sec={0: 4.0, 1: 4.0},
            overlap_intervals=[(3.0, 4.0)],
            overlap_duration_sec=1.0,
        )
        transcript.speech_duration_sec = 7.0
        report = self.gate.evaluate(transcript, diarization=diarization)
        self.assertIn("HIGH_SPEAKER_OVERLAP", {f.code for f in report.findings})

    def test_true_stereo_overlap_is_not_penalized(self) -> None:
        transcript = make_pass(
            "salam buyurun müraciətinizi yoxlayıram zəhmət olmasa məlumatı bildirin"
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 4.0, 0), SpeakerTurn(3.0, 7.0, 1)],
            speaker_durations_sec={0: 4.0, 1: 4.0},
            overlap_intervals=[(3.0, 4.0)],
            overlap_duration_sec=1.0,
            strategy="stereo_channels",
        )
        transcript.speech_duration_sec = 7.0
        report = self.gate.evaluate(transcript, diarization=diarization)
        self.assertNotIn("HIGH_SPEAKER_OVERLAP", {f.code for f in report.findings})


if __name__ == "__main__":
    unittest.main()
