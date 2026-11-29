from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import AudioProfile


@dataclass(slots=True)
class DecodedAudio:
    samples: np.ndarray
    sample_rate: int
    channels: int
    sample_width_bits: int
    codec: str
    container: str


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(value, 1e-12))


def decode_audio(path: str | Path) -> DecodedAudio:
    """Decode common PBX containers/codecs to an in-memory PCM16 channel matrix."""
    import av

    audio_path = Path(path)
    try:
        container = av.open(str(audio_path))
    except (av.error.FFmpegError, OSError) as error:
        raise ValueError(f"Unable to open audio container: {audio_path.name}") from error

    with container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {audio_path.name}")
        stream = container.streams.audio[0]
        channels = int(stream.codec_context.channels or 0)
        sample_rate = int(stream.codec_context.sample_rate or 0)
        if channels not in (1, 2):
            raise ValueError(
                f"Only mono/stereo audio is supported; got {channels} channels"
            )
        if sample_rate <= 0:
            raise ValueError("Audio stream has no valid sample rate")

        layout = "mono" if channels == 1 else "stereo"
        resampler = av.AudioResampler(format="s16p", layout=layout, rate=sample_rate)
        chunks: list[np.ndarray] = []

        def append_frame(frame) -> None:
            array = frame.to_ndarray()
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.shape[0] != channels:
                raise ValueError(
                    f"Unexpected decoded channel layout: {array.shape[0]} != {channels}"
                )
            chunks.append(array.astype("<i2", copy=False).T.copy())

        for frame in container.decode(stream):
            for converted in resampler.resample(frame):
                append_frame(converted)
        for converted in resampler.resample(None):
            append_frame(converted)

        if not chunks:
            raise ValueError(f"Audio stream contains no decodable samples: {audio_path.name}")
        samples = np.concatenate(chunks, axis=0)
        codec_format = getattr(stream.codec_context, "format", None)
        source_bits = int(getattr(codec_format, "bits", 0) or 16)
        return DecodedAudio(
            samples=samples,
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bits=source_bits,
            codec=str(stream.codec_context.name or "unknown"),
            container=str(container.format.name or "unknown"),
        )


def load_pcm16(path: str | Path) -> tuple[np.ndarray, int, int]:
    decoded = decode_audio(path)
    return decoded.samples, decoded.sample_rate, decoded.channels


def load_pcm16_mono(path: str | Path) -> tuple[np.ndarray, int]:
    samples, sample_rate, channels = load_pcm16(path)
    if channels == 1:
        return samples[:, 0], sample_rate
    mono = np.mean(samples.astype(np.float32), axis=1)
    return np.clip(np.rint(mono), -32768, 32767).astype("<i2"), sample_rate


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    source_times = np.arange(audio.size, dtype=np.float64) / source_rate
    target_size = int(round(audio.size * target_rate / source_rate))
    target_times = np.arange(target_size, dtype=np.float64) / target_rate
    return np.interp(target_times, source_times, audio).astype(np.float32)


def resample_swr(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Band-limited mono resampling through FFmpeg's libswresample.

    Telephony audio is commonly 8 kHz while Whisper consumes 16 kHz audio.  A
    band-limited resampler avoids the imaging artifacts introduced by linear
    interpolation and keeps the output length deterministic for timestamps.
    """
    signal = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate:
        return signal
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if signal.size == 0:
        return signal

    import av

    frame = av.AudioFrame.from_ndarray(
        signal.reshape(1, -1), format="fltp", layout="mono"
    )
    frame.sample_rate = source_rate
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_rate)
    converted = list(resampler.resample(frame))
    converted.extend(resampler.resample(None))
    if not converted:
        return np.empty(0, dtype=np.float32)
    result = np.concatenate(
        [item.to_ndarray().reshape(-1) for item in converted]
    ).astype(np.float32, copy=False)
    expected = int(round(signal.size * target_rate / source_rate))
    if result.size > expected:
        return result[:expected]
    if result.size < expected:
        return np.pad(result, (0, expected - result.size))
    return result


def pcm16_chunks(
    audio_path: str | Path,
    *,
    target_sample_rate: int = 16000,
    chunk_ms: int = 100,
) -> tuple[list[bytes], float]:
    """Decode mono audio into deterministic little-endian PCM16 chunks."""
    if target_sample_rate <= 0:
        raise ValueError("Target sample rate must be positive")
    if chunk_ms <= 0:
        raise ValueError("Chunk duration must be positive")
    pcm16, source_rate = load_pcm16_mono(audio_path)
    resampled = resample_swr(pcm16, source_rate, target_sample_rate)
    rendered = np.clip(np.rint(resampled), -32768, 32767).astype("<i2")
    chunk_samples = target_sample_rate * chunk_ms // 1000
    if chunk_samples <= 0:
        raise ValueError("Chunk duration is below one audio sample")
    chunks = [
        rendered[offset : offset + chunk_samples].tobytes()
        for offset in range(0, rendered.size, chunk_samples)
    ]
    return chunks, rendered.size / target_sample_rate


class AudioInspector:
    def __init__(self, vad_mode: int = 2) -> None:
        self.vad_mode = vad_mode

    def inspect(self, path: str | Path) -> AudioProfile:
        import webrtcvad

        decoded = decode_audio(path)
        samples = decoded.samples
        sample_rate = decoded.sample_rate
        channels = decoded.channels
        if channels == 1:
            pcm16 = samples[:, 0]
        else:
            mono = np.mean(samples.astype(np.float32), axis=1)
            pcm16 = np.clip(np.rint(mono), -32768, 32767).astype("<i2")
        signal = pcm16.astype(np.float32) / 32768.0
        duration = signal.size / sample_rate

        vad_sample_rate = sample_rate if sample_rate in (8000, 16000, 32000, 48000) else 16000
        vad_pcm16 = np.clip(
            np.rint(resample_linear(pcm16, sample_rate, vad_sample_rate)),
            -32768,
            32767,
        ).astype("<i2")
        frame_ms = 30
        frame_samples = vad_sample_rate * frame_ms // 1000
        if vad_pcm16.size < frame_samples:
            vad_pcm16 = np.pad(vad_pcm16, (0, frame_samples - vad_pcm16.size))
        usable = vad_pcm16.size // frame_samples * frame_samples
        frames_i16 = vad_pcm16[:usable].reshape(-1, frame_samples)
        frames = frames_i16.astype(np.float32) / 32768.0
        frame_db = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1) + 1e-12) + 1e-12)

        vad = webrtcvad.Vad(self.vad_mode)
        speech_mask = np.array(
            [vad.is_speech(frame.tobytes(), vad_sample_rate) for frame in frames_i16],
            dtype=bool,
        )
        speech_db = frame_db[speech_mask]
        nonspeech_db = frame_db[~speech_mask]
        speech_level = (
            float(np.median(speech_db)) if speech_db.size else float(np.percentile(frame_db, 90))
        )
        nonspeech_level = (
            float(np.median(nonspeech_db))
            if nonspeech_db.size
            else float(np.percentile(frame_db, 10))
        )
        peak = float(np.max(np.abs(signal)))
        rms = float(np.sqrt(np.mean(signal**2)))
        speech_sec = min(
            duration, float(np.sum(speech_mask)) * frame_ms / 1000.0
        )
        clipped_pct = float(np.mean(np.abs(pcm16.astype(np.int32)) >= 32760) * 100.0)

        return AudioProfile(
            path=str(Path(path)),
            channels=channels,
            sample_rate_hz=sample_rate,
            sample_width_bits=decoded.sample_width_bits,
            duration_sec=round(duration, 3),
            peak_dbfs=round(_dbfs(peak), 2),
            rms_dbfs=round(_dbfs(rms), 2),
            clipped_sample_pct=round(clipped_pct, 6),
            vad_speech_sec=round(speech_sec, 3),
            vad_speech_pct=round(speech_sec / max(duration, 1e-9) * 100.0, 2),
            median_speech_dbfs=round(speech_level, 2),
            median_nonspeech_dbfs=round(nonspeech_level, 2),
            level_separation_db=round(speech_level - nonspeech_level, 2),
            codec=decoded.codec,
            container=decoded.container,
        )
