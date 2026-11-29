from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from azcall.models import (
    DiarizationResult,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.transcription import WhisperTranscriber, speaker_windows


class FakeWhisperModel:
    def __init__(self) -> None:
        self.call_count = 0

    def transcribe(self, audio, **options):
        self.call_count += 1
        word_text = " left" if self.call_count == 1 else " right"
        word = SimpleNamespace(start=0.1, end=0.5, word=word_text, probability=0.95)
        segment = SimpleNamespace(
            start=0.1,
            end=0.5,
            text=word_text,
            words=[word],
            avg_logprob=-0.1,
            no_speech_prob=0.0,
        )
        info = SimpleNamespace(language="az", language_probability=0.99)
        return iter([segment]), info


class FakeRepairModel:
    def __init__(self, words: list[str]) -> None:
        self.words = words

    def transcribe(self, audio, **options):
        words = [
            SimpleNamespace(
                start=0.1 + index * 0.3,
                end=0.35 + index * 0.3,
                word=f" {text}",
                probability=0.94,
            )
            for index, text in enumerate(self.words)
        ]
        segment = SimpleNamespace(
            start=words[0].start,
            end=words[-1].end,
            text="".join(word.word for word in words),
            words=words,
            avg_logprob=-0.05,
            no_speech_prob=0.0,
        )
        return iter([segment]), SimpleNamespace(
            language="az", language_probability=0.99
        )


class StereoTranscriptionTests(unittest.TestCase):
    @staticmethod
    def _write_mono(path: Path, sample_rate: int = 8000) -> None:
        time = np.arange(sample_rate * 2) / sample_rate
        signal = (np.sin(2 * np.pi * 300 * time) * 7000).astype("<i2")
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(signal.tobytes())

    @staticmethod
    def _weak_primary() -> TranscriptPass:
        words = [
            Word(0.2, 0.5, " ödəniş", 0.25),
            Word(0.5, 0.9, " edirəm", 0.35),
        ]
        return TranscriptPass(
            name="primary",
            model="fake",
            language="az",
            language_probability=0.99,
            audio_duration_sec=2.0,
            speech_duration_sec=1.0,
            elapsed_sec=0.1,
            segments=[TranscriptSegment(0.2, 0.9, "ödəniş edirəm", words=words)],
        )

    def test_primary_decodes_stereo_channels_independently(self) -> None:
        sample_rate = 8000
        time = np.arange(sample_rate) / sample_rate
        stereo = np.column_stack(
            [
                (np.sin(2 * np.pi * 300 * time) * 7000).astype("<i2"),
                (np.sin(2 * np.pi * 600 * time) * 7000).astype("<i2"),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "separate-channels.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(stereo.tobytes())
            transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
            transcriber.model_name = "fake"
            transcriber._model = FakeWhisperModel()
            diarization = DiarizationResult(
                sample_rate_hz=sample_rate,
                turns=[SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(0.0, 1.0, 1)],
                speaker_durations_sec={0: 1.0, 1: 1.0},
                overlap_intervals=[(0.0, 1.0)],
                overlap_duration_sec=1.0,
                strategy="stereo_channels",
            )
            result = transcriber.primary(
                path,
                audio_duration_sec=1.0,
                speech_duration_sec=1.0,
                context_prompt=None,
                diarization=diarization,
            )
        self.assertEqual(transcriber._model.call_count, 2)
        self.assertEqual([word.speaker for word in result.words], [0, 1])
        self.assertEqual([word.text.strip() for word in result.words], ["left", "right"])

    def test_selective_repair_accepts_bounded_supported_decode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            self._write_mono(path)
            transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
            transcriber.model_name = "fake"
            transcriber._model = FakeRepairModel(["ödəniş", "edirəm"])
            result = transcriber.selective_repair(
                path,
                self._weak_primary(),
                [{"start": 0.0, "end": 1.2}],
                DiarizationResult(
                    8000,
                    [SpeakerTurn(0.0, 1.2, 0)],
                    {0: 1.2},
                    [],
                    0.0,
                ),
            )
        self.assertEqual(result.metadata["regions_accepted"], 1)
        self.assertTrue(all(word.probability > 0.9 for word in result.words))

    def test_selective_repair_rejects_large_text_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            self._write_mono(path)
            transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
            transcriber.model_name = "fake"
            transcriber._model = FakeRepairModel(["tamamilə", "başqa"])
            result = transcriber.selective_repair(
                path,
                self._weak_primary(),
                [{"start": 0.0, "end": 1.2}],
                DiarizationResult(
                    8000,
                    [SpeakerTurn(0.0, 1.2, 0)],
                    {0: 1.2},
                    [],
                    0.0,
                ),
            )
        self.assertEqual(result.metadata["regions_accepted"], 0)
        self.assertEqual([word.text.strip() for word in result.words], ["ödəniş", "edirəm"])

    def test_speaker_windows_only_use_requested_speaker_turns(self) -> None:
        diarization = DiarizationResult(
            8000,
            [
                SpeakerTurn(0.0, 0.8, 0),
                SpeakerTurn(0.9, 1.4, 1),
                SpeakerTurn(1.5, 2.0, 0),
            ],
            {0: 1.3, 1: 0.5},
            [],
            0.0,
        )
        windows = speaker_windows(diarization, 1, 2.0)
        self.assertEqual(windows, [(0.65, 1.65)])
        contextual = speaker_windows(
            diarization,
            0,
            2.0,
            merge_gap_seconds=3.0,
            padding_seconds=1.0,
        )
        self.assertEqual(contextual, [(0.0, 2.0)])

    def test_speaker_conditioned_decode_preserves_explicit_speakers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            self._write_mono(path)
            transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
            transcriber.model_name = "fake"
            transcriber._model = FakeWhisperModel()
            diarization = DiarizationResult(
                8000,
                [SpeakerTurn(0.0, 0.9, 0), SpeakerTurn(1.0, 1.9, 1)],
                {0: 0.9, 1: 0.9},
                [],
                0.0,
            )
            result = transcriber.speaker_conditioned(
                path,
                audio_duration_sec=2.0,
                speech_duration_sec=1.8,
                diarization=diarization,
            )
        self.assertEqual([word.speaker for word in result.words], [0, 1])
        self.assertEqual(result.metadata["window_count"], 2)
        self.assertFalse(result.metadata["auto_promotion_allowed"])

    def test_speaker_conditioned_decode_excludes_tied_overlap_words(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            self._write_mono(path)
            transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
            transcriber.model_name = "fake"
            transcriber._model = FakeWhisperModel()
            diarization = DiarizationResult(
                8000,
                [SpeakerTurn(0.0, 1.0, 0), SpeakerTurn(0.0, 1.0, 1)],
                {0: 1.0, 1: 1.0},
                [(0.0, 1.0)],
                1.0,
            )
            result = transcriber.speaker_conditioned(
                path,
                audio_duration_sec=2.0,
                speech_duration_sec=1.0,
                diarization=diarization,
            )
        self.assertEqual(result.words, [])
        self.assertEqual(result.metadata["ambiguous_words_excluded"], 2)


if __name__ == "__main__":
    unittest.main()
