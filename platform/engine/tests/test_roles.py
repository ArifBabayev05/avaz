from __future__ import annotations

import unittest

from azcall.models import (
    DiarizationResult,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.roles import infer_roles, role_confidence


class RoleInferenceTests(unittest.TestCase):
    def test_role_confidence_requires_strong_lexical_evidence(self) -> None:
        self.assertLess(role_confidence({0: 0.9, 1: 0.7}), 0.55)
        self.assertGreater(role_confidence({0: 7.0, 1: 2.0}), 0.8)

    def test_assigns_operator_from_call_center_language(self) -> None:
        words = [
            Word(0.2, 0.7, " Buyurun", 0.95),
            Word(0.7, 1.1, " necə", 0.95),
            Word(1.1, 1.5, " kömək", 0.95),
            Word(1.5, 1.9, " edə", 0.95),
            Word(1.9, 2.3, " bilərəm?", 0.95),
            Word(2.5, 2.9, " Salam", 0.95),
            Word(2.9, 3.4, " ödəniş", 0.95),
            Word(3.4, 3.9, " etmişəm", 0.95),
        ]
        transcript = TranscriptPass(
            name="primary",
            model="test",
            language="az",
            language_probability=1.0,
            audio_duration_sec=4.0,
            speech_duration_sec=3.5,
            elapsed_sec=0.0,
            segments=[TranscriptSegment(0.2, 3.9, "test", words=words)],
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 2.4, 1), SpeakerTurn(2.4, 4.0, 0)],
            speaker_durations_sec={0: 1.6, 1: 2.4},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )
        mapping, scores = infer_roles(transcript, diarization, "Test Operator")
        self.assertEqual(mapping[1], "operator")
        self.assertEqual(mapping[0], "customer")
        self.assertGreater(scores[1], scores[0])
        self.assertTrue(all(word.role == "Test Operator" for word in words[:5]))

    def test_advisory_language_produces_confident_operator_mapping(self) -> None:
        phrases = [
            (0, " Adınıza"),
            (0, " baxıram."),
            (0, " Səbirli"),
            (0, " olun,"),
            (0, " öhdəliyiniz"),
            (0, " görünür."),
            (0, " Ödəniş"),
            (0, " edin."),
            (1, " Başa"),
            (1, " düşdüm."),
        ]
        words = [
            Word(
                index * 0.4,
                index * 0.4 + 0.35,
                text,
                0.95,
                speaker=speaker,
            )
            for index, (speaker, text) in enumerate(phrases)
        ]
        transcript = TranscriptPass(
            "primary",
            "test",
            "az",
            1.0,
            4.0,
            3.8,
            0.0,
            [TranscriptSegment(0.0, 4.0, "test", words=words)],
            metadata={"speaker_conditioned": True},
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 3.2, 0), SpeakerTurn(3.2, 4.0, 1)],
            speaker_durations_sec={0: 3.2, 1: 0.8},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )

        mapping, scores = infer_roles(transcript, diarization, "Test Operator")

        self.assertEqual(mapping, {0: "operator", 1: "customer"})
        self.assertGreaterEqual(role_confidence(scores), 0.55)

    def test_marks_words_inside_overlap(self) -> None:
        word = Word(1.0, 1.4, " Bəli", 0.9)
        transcript = TranscriptPass(
            "primary",
            "test",
            "az",
            1.0,
            2.0,
            1.8,
            0.0,
            [TranscriptSegment(1.0, 1.4, "Bəli", words=[word])],
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 1.5, 0), SpeakerTurn(1.1, 2.0, 1)],
            speaker_durations_sec={0: 1.5, 1: 0.9},
            overlap_intervals=[(1.1, 1.5)],
            overlap_duration_sec=0.4,
        )
        infer_roles(transcript, diarization)
        self.assertTrue(word.overlap)
        self.assertIsNone(word.speaker)
        self.assertIsNone(word.role)
        self.assertEqual(word.speaker_candidates, [0, 1])
        self.assertEqual(word.speaker_confidence, 0.0)
        self.assertEqual(word.attribution, "ambiguous_overlap")

    def test_does_not_guess_a_speaker_across_a_diarization_gap(self) -> None:
        word = Word(1.0, 1.2, " Bəli", 0.9)
        transcript = TranscriptPass(
            "primary",
            "test",
            "az",
            1.0,
            2.0,
            0.8,
            0.0,
            [TranscriptSegment(1.0, 1.2, "Bəli", words=[word])],
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 0.8, 0), SpeakerTurn(1.4, 2.0, 1)],
            speaker_durations_sec={0: 0.8, 1: 0.6},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )

        infer_roles(transcript, diarization)

        self.assertIsNone(word.speaker)
        self.assertIsNone(word.role)
        self.assertEqual(word.attribution, "unassigned_gap")
        self.assertEqual(word.speaker_candidates, [])

    def test_marks_strong_ivr_segment_as_system(self) -> None:
        words = [
            Word(0.0, 0.4, " Danışıq", 0.9),
            Word(0.4, 0.8, " qeydə", 0.9),
            Word(0.8, 1.2, " alınır", 0.9),
        ]
        transcript = TranscriptPass(
            "primary",
            "test",
            "az",
            1.0,
            2.0,
            1.2,
            0.0,
            [TranscriptSegment(0.0, 1.2, "Danışıq qeydə alınır", words=words)],
        )
        diarization = DiarizationResult(
            sample_rate_hz=16000,
            turns=[SpeakerTurn(0.0, 1.2, 0)],
            speaker_durations_sec={0: 1.2},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
        )
        infer_roles(transcript, diarization)
        self.assertTrue(all(word.role == "system" for word in words))

    def test_preserves_channel_speaker_for_true_stereo(self) -> None:
        words = [Word(0.2, 0.6, " Buyurun", 0.95, speaker=1)]
        transcript = TranscriptPass(
            "primary",
            "test",
            "az",
            1.0,
            1.0,
            1.0,
            0.0,
            [TranscriptSegment(0.2, 0.6, "Buyurun", words=words)],
        )
        diarization = DiarizationResult(
            sample_rate_hz=8000,
            turns=[SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(0.0, 1.0, 1)],
            speaker_durations_sec={0: 1.0, 1: 1.0},
            overlap_intervals=[(0.0, 1.0)],
            overlap_duration_sec=1.0,
            strategy="stereo_channels",
        )
        infer_roles(transcript, diarization)
        self.assertEqual(words[0].speaker, 1)
        self.assertTrue(words[0].overlap)
        self.assertEqual(words[0].attribution, "channel_assigned")
        self.assertEqual(words[0].speaker_confidence, 1.0)

    def test_preserves_speaker_conditioned_assignment_for_mono(self) -> None:
        words = [Word(0.2, 0.6, " Buyurun", 0.95, speaker=1)]
        transcript = TranscriptPass(
            "speaker_conditioned",
            "test",
            "az",
            1.0,
            1.0,
            1.0,
            0.0,
            [TranscriptSegment(0.2, 0.6, "Buyurun", words=words)],
            metadata={"speaker_conditioned": True},
        )
        diarization = DiarizationResult(
            sample_rate_hz=8000,
            turns=[SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(0.4, 1.0, 1)],
            speaker_durations_sec={0: 1.0, 1: 0.6},
            overlap_intervals=[(0.4, 1.0)],
            overlap_duration_sec=0.6,
            strategy="model",
        )
        infer_roles(transcript, diarization)
        self.assertEqual(words[0].speaker, 1)


if __name__ == "__main__":
    unittest.main()
