from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from azcall.audio import AudioInspector, decode_audio, load_pcm16_mono, resample_swr


class AudioInputTests(unittest.TestCase):
    def test_band_limited_resampler_is_length_stable(self) -> None:
        source_rate = 8000
        time = np.arange(source_rate, dtype=np.float32) / source_rate
        signal = np.sin(2 * np.pi * 700 * time).astype(np.float32)
        converted = resample_swr(signal, source_rate, 16000)
        self.assertEqual(converted.dtype, np.dtype("float32"))
        self.assertEqual(converted.shape, (16000,))
        self.assertTrue(np.all(np.isfinite(converted)))

    def test_band_limited_resampler_rejects_invalid_rate(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            resample_swr(np.ones(10, dtype=np.float32), 0, 16000)

    @staticmethod
    def _write_encoded(path: Path, codec: str, sample_rate: int = 16000) -> None:
        import av

        time = np.arange(sample_rate) / sample_rate
        signal = (np.sin(2 * np.pi * 260 * time) * 9000).astype("int16")
        output = av.open(str(path), "w")
        stream = output.add_stream(codec, rate=sample_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            signal.reshape(1, -1), format="s16p", layout="mono"
        )
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
        output.close()

    def test_stereo_pcm_is_profiled_and_downmixed(self) -> None:
        sample_rate = 8000
        seconds = 1.0
        time = np.arange(int(sample_rate * seconds)) / sample_rate
        left = (np.sin(2 * np.pi * 440 * time) * 9000).astype("<i2")
        right = (np.sin(2 * np.pi * 660 * time) * 5000).astype("<i2")
        stereo = np.column_stack([left, right])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(stereo.tobytes())
            profile = AudioInspector().inspect(path)
            mono, actual_rate = load_pcm16_mono(path)
        self.assertEqual(profile.channels, 2)
        self.assertEqual(profile.sample_rate_hz, 8000)
        self.assertEqual(actual_rate, 8000)
        self.assertEqual(mono.shape[0], stereo.shape[0])

    def test_decodes_non_pcm16_wav_and_resamples_vad_rate(self) -> None:
        sample_rate = 11025
        time = np.arange(sample_rate) / sample_rate
        unsigned_8bit = np.clip(
            np.rint(128 + np.sin(2 * np.pi * 300 * time) * 70), 0, 255
        ).astype("uint8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pbx-u8.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(1)
                wav.setframerate(sample_rate)
                wav.writeframes(unsigned_8bit.tobytes())
            decoded = decode_audio(path)
            profile = AudioInspector().inspect(path)
        self.assertEqual(decoded.samples.dtype, np.dtype("int16"))
        self.assertEqual(decoded.sample_rate, sample_rate)
        self.assertEqual(decoded.sample_width_bits, 8)
        self.assertEqual(profile.sample_rate_hz, sample_rate)
        self.assertEqual(profile.codec, "pcm_u8")

    def test_short_audio_is_profiled_instead_of_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(np.zeros(80, dtype="<i2").tobytes())
            profile = AudioInspector().inspect(path)
        self.assertAlmostEqual(profile.duration_sec, 0.01, places=3)
        self.assertLessEqual(profile.vad_speech_sec, profile.duration_sec)

    def test_invalid_container_has_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-audio.bin"
            path.write_bytes(b"this is not an audio stream")
            with self.assertRaisesRegex(ValueError, "Unable to open audio container"):
                decode_audio(path)

    def test_decodes_common_pbx_and_compressed_codecs(self) -> None:
        cases = (
            ("mulaw.wav", "pcm_mulaw", 16000),
            ("alaw.wav", "pcm_alaw", 16000),
            ("audio.flac", "flac", 16000),
            ("audio.mp3", "libmp3lame", 16000),
            ("audio.m4a", "aac", 16000),
            ("audio.ogg", "libopus", 48000),
        )
        with tempfile.TemporaryDirectory() as directory:
            for filename, encoder, expected_rate in cases:
                with self.subTest(codec=encoder):
                    path = Path(directory) / filename
                    self._write_encoded(path, encoder)
                    decoded = decode_audio(path)
                    self.assertEqual(decoded.channels, 1)
                    self.assertEqual(decoded.sample_rate, expected_rate)
                    self.assertGreater(decoded.samples.shape[0], 15000)


if __name__ == "__main__":
    unittest.main()
