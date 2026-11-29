from __future__ import annotations

from pathlib import Path

from .audio import load_pcm16, load_pcm16_mono, resample_linear
from .models import DiarizationResult, SpeakerTurn


def merge_intervals(
    intervals: list[tuple[float, float]], gap: float = 0.0
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def interval_duration(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in merge_intervals(intervals))


def _mask_to_intervals(mask, frame_seconds: float) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    start: float | None = None
    for index, active in enumerate(mask):
        if active and start is None:
            start = index * frame_seconds
        if not active and start is not None:
            raw.append((start, index * frame_seconds))
            start = None
    if start is not None:
        raw.append((start, len(mask) * frame_seconds))
    return [
        (left, right)
        for left, right in merge_intervals(raw, gap=0.24)
        if right - left >= 0.18
    ]


def _probability_mask_to_intervals(
    mask,
    frame_seconds: float,
    *,
    min_duration_on: float,
    min_duration_off: float,
    duration_sec: float,
) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    start: float | None = None
    for index, active in enumerate(mask):
        if active and start is None:
            start = index * frame_seconds
        elif not active and start is not None:
            raw.append((start, min(duration_sec, index * frame_seconds)))
            start = None
    if start is not None:
        raw.append((start, min(duration_sec, len(mask) * frame_seconds)))
    return [
        (left, right)
        for left, right in merge_intervals(raw, gap=min_duration_off)
        if right - left >= min_duration_on
    ]


class PyannoteOverlapDetector:
    """Read overlap probabilities directly from a Pyannote powerset model.

    sherpa-onnx uses the hard argmax cardinality for diarization. A conservative
    soft overlap probability catches additional overlap while leaving speaker
    clustering and all non-overlap turns untouched.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        probability_threshold: float,
        min_duration_on: float = 0.18,
        min_duration_off: float = 0.20,
        window_shift_ratio: float = 0.1,
        num_threads: int = 8,
    ) -> None:
        if not 0.0 < probability_threshold < 1.0:
            raise ValueError("Overlap probability threshold must be between 0 and 1")
        if min_duration_on < 0 or min_duration_off < 0:
            raise ValueError("Overlap minimum durations cannot be negative")
        if not 0.0 < window_shift_ratio <= 1.0:
            raise ValueError("Overlap window shift ratio must be in (0, 1]")

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        metadata = self._session.get_modelmeta().custom_metadata_map
        required = {
            "sample_rate",
            "window_size",
            "receptive_field_shift",
            "num_classes",
            "num_speakers",
            "powerset_max_classes",
        }
        missing = sorted(required - metadata.keys())
        if missing:
            raise ValueError(
                "Overlap model metadata is incomplete: " + ", ".join(missing)
            )
        if (
            int(metadata["num_classes"]) != 7
            or int(metadata["num_speakers"]) != 3
            or int(metadata["powerset_max_classes"]) != 2
        ):
            raise ValueError("Unsupported Pyannote powerset layout")
        self.sample_rate = int(metadata["sample_rate"])
        self.window_size = int(metadata["window_size"])
        self.receptive_field_shift = int(metadata["receptive_field_shift"])
        self.window_shift = max(1, int(self.window_size * window_shift_ratio))
        self.probability_threshold = probability_threshold
        self.min_duration_on = min_duration_on
        self.min_duration_off = min_duration_off
        self._input_name = self._session.get_inputs()[0].name

    def _chunk_starts(self, sample_count: int) -> list[int]:
        if sample_count <= self.window_size:
            return [0]
        full = (sample_count - self.window_size) // self.window_shift + 1
        starts = [index * self.window_shift for index in range(full)]
        if (sample_count - self.window_size) % self.window_shift:
            starts.append(full * self.window_shift)
        return starts

    def process(self, audio) -> list[tuple[float, float]]:
        import numpy as np

        signal = np.asarray(audio, dtype=np.float32)
        if signal.ndim != 1:
            raise ValueError("Overlap detector expects mono audio")
        if not len(signal):
            return []
        starts = self._chunk_starts(len(signal))
        expected_frames = (
            self.window_size + (len(starts) - 1) * self.window_shift
        ) // self.receptive_field_shift + 1
        probability_sum = np.zeros(expected_frames, dtype=np.float32)
        weights = np.zeros(expected_frames, dtype=np.float32)

        for start_sample in starts:
            chunk = np.zeros(self.window_size, dtype=np.float32)
            available = max(0, min(self.window_size, len(signal) - start_sample))
            if available:
                chunk[:available] = signal[start_sample : start_sample + available]
            logits = self._session.run(
                None, {self._input_name: chunk.reshape(1, 1, -1)}
            )[0][0]
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
            overlap = probabilities[:, 4:].sum(axis=-1)
            start_frame = int(start_sample / self.receptive_field_shift + 0.5)
            stop_frame = min(start_frame + len(overlap), expected_frames)
            usable = stop_frame - start_frame
            probability_sum[start_frame:stop_frame] += overlap[:usable]
            weights[start_frame:stop_frame] += 1.0

        keep = min(
            expected_frames,
            len(signal) // self.receptive_field_shift + 1,
        )
        averaged = probability_sum[:keep] / np.maximum(weights[:keep], 1e-12)
        frame_seconds = self.receptive_field_shift / self.sample_rate
        return _probability_mask_to_intervals(
            averaged >= self.probability_threshold,
            frame_seconds,
            min_duration_on=self.min_duration_on,
            min_duration_off=self.min_duration_off,
            duration_sec=len(signal) / self.sample_rate,
        )


def _stereo_channel_diarization(samples, sample_rate: int) -> DiarizationResult:
    import numpy as np
    import webrtcvad

    vad_sample_rate = sample_rate if sample_rate in (8000, 16000, 32000, 48000) else 16000
    if vad_sample_rate != sample_rate:
        samples = np.column_stack(
            [
                resample_linear(samples[:, channel], sample_rate, vad_sample_rate)
                for channel in (0, 1)
            ]
        )
    frame_ms = 30
    frame_seconds = frame_ms / 1000.0
    frame_samples = vad_sample_rate * frame_ms // 1000
    usable = samples.shape[0] // frame_samples * frame_samples
    if usable == 0:
        return DiarizationResult(
            sample_rate_hz=sample_rate,
            turns=[],
            speaker_durations_sec={0: 0.0, 1: 0.0},
            overlap_intervals=[],
            overlap_duration_sec=0.0,
            strategy="stereo_channels",
        )
    turns: list[SpeakerTurn] = []
    speaker_intervals: dict[int, list[tuple[float, float]]] = {}
    for speaker in (0, 1):
        frames = samples[:usable, speaker].reshape(-1, frame_samples)
        vad = webrtcvad.Vad(2)
        vad_mask = np.array(
            [
                vad.is_speech(
                    np.clip(np.rint(frame), -32768, 32767)
                    .astype("<i2")
                    .tobytes(),
                    vad_sample_rate,
                )
                for frame in frames
            ],
            dtype=bool,
        )
        # Reject codec artifacts marked as voice when the channel energy is near silence.
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-9)
        floor = max(12.0, float(np.percentile(rms, 20)) * 1.8)
        mask = vad_mask & (rms >= floor)
        intervals = _mask_to_intervals(mask, frame_seconds)
        speaker_intervals[speaker] = intervals
        turns.extend(
            SpeakerTurn(round(start, 3), round(end, 3), speaker)
            for start, end in intervals
        )
    turns.sort(key=lambda turn: (turn.start, turn.end, turn.speaker))
    overlaps: list[tuple[float, float]] = []
    for left_start, left_end in speaker_intervals[0]:
        for right_start, right_end in speaker_intervals[1]:
            if right_start >= left_end:
                break
            overlap_start = max(left_start, right_start)
            overlap_end = min(left_end, right_end)
            if overlap_end > overlap_start:
                overlaps.append((overlap_start, overlap_end))
    overlaps = merge_intervals(overlaps)
    return DiarizationResult(
        sample_rate_hz=sample_rate,
        turns=turns,
        speaker_durations_sec={
            speaker: round(interval_duration(intervals), 3)
            for speaker, intervals in speaker_intervals.items()
        },
        overlap_intervals=overlaps,
        overlap_duration_sec=round(interval_duration(overlaps), 3),
        strategy="stereo_channels",
    )


def has_separate_stereo_channels(samples) -> bool:
    """Distinguish true two-leg stereo from dual-mono PBX exports."""
    import numpy as np

    if samples.ndim != 2 or samples.shape[1] != 2:
        return False
    left = samples[:, 0].astype(np.float32)
    right = samples[:, 1].astype(np.float32)
    left_rms = float(np.sqrt(np.mean(left**2) + 1e-9))
    right_rms = float(np.sqrt(np.mean(right**2) + 1e-9))
    if left_rms <= 2.0 or right_rms <= 2.0:
        return False
    correlation = float(np.corrcoef(left, right)[0, 1])
    return bool(np.isfinite(correlation) and abs(correlation) < 0.94)


class SpeakerDiarizer:
    def __init__(
        self,
        segmentation_model: str | Path,
        embedding_model: str | Path,
        num_speakers: int = 2,
        num_threads: int = 8,
        window_shift_ratio: float = 0.1,
        clustering_threshold: float = 0.5,
        min_duration_on: float = 0.18,
        min_duration_off: float = 0.20,
        overlap_probability_threshold: float | None = None,
    ) -> None:
        import sherpa_onnx

        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation_model),
                    window_shift_ratio=window_shift_ratio,
                ),
                num_threads=num_threads,
                provider="cpu",
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding_model),
                num_threads=num_threads,
                provider="cpu",
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_speakers,
                threshold=clustering_threshold,
            ),
            min_duration_on=min_duration_on,
            min_duration_off=min_duration_off,
        )
        if not config.validate():
            raise ValueError("Invalid speaker diarization model configuration")
        self._runtime = sherpa_onnx.OfflineSpeakerDiarization(config)
        self._overlap_detector = (
            PyannoteOverlapDetector(
                segmentation_model,
                probability_threshold=overlap_probability_threshold,
                min_duration_on=min_duration_on,
                min_duration_off=min_duration_off,
                window_shift_ratio=window_shift_ratio,
                num_threads=num_threads,
            )
            if overlap_probability_threshold is not None
            else None
        )

    def process(self, path: str | Path) -> DiarizationResult:
        samples, sample_rate, channels = load_pcm16(path)
        if channels == 2 and has_separate_stereo_channels(samples):
            return _stereo_channel_diarization(samples, sample_rate)

        pcm16, sample_rate = load_pcm16_mono(path)
        signal = pcm16.astype("float32") / 32768.0
        audio = resample_linear(signal, sample_rate, self._runtime.sample_rate)
        raw = self._runtime.process(audio).sort_by_start_time()
        turns = [
            SpeakerTurn(
                start=round(float(segment.start), 3),
                end=round(float(segment.end), 3),
                speaker=int(segment.speaker),
            )
            for segment in raw
        ]

        speaker_ids = sorted({turn.speaker for turn in turns})
        speaker_durations = {
            speaker: round(
                interval_duration(
                    [(turn.start, turn.end) for turn in turns if turn.speaker == speaker]
                ),
                3,
            )
            for speaker in speaker_ids
        }
        overlaps: list[tuple[float, float]] = []
        for left_index, left in enumerate(turns):
            for right in turns[left_index + 1 :]:
                if right.start >= left.end:
                    break
                if left.speaker == right.speaker:
                    continue
                start = max(left.start, right.start)
                end = min(left.end, right.end)
                if end > start:
                    overlaps.append((start, end))
        if self._overlap_detector is not None:
            overlaps.extend(self._overlap_detector.process(audio))
        overlaps = merge_intervals(overlaps)

        return DiarizationResult(
            sample_rate_hz=self._runtime.sample_rate,
            turns=turns,
            speaker_durations_sec=speaker_durations,
            overlap_intervals=overlaps,
            overlap_duration_sec=round(interval_duration(overlaps), 3),
            strategy=(
                "model+probabilistic_overlap"
                if self._overlap_detector is not None
                else "model"
            ),
        )
