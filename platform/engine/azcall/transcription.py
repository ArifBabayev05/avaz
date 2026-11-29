from __future__ import annotations

import time
import ctypes
import os
import sys
from difflib import SequenceMatcher
from pathlib import Path

from .audio import decode_audio as decode_source_audio
from .audio import resample_linear, resample_swr
from .diarization import merge_intervals
from .models import DiarizationResult, TranscriptPass, TranscriptSegment, Word


_WINDOWS_DLL_HANDLES: list[object] = []
_WINDOWS_DLL_FILES: set[str] = set()


def configure_windows_cuda_dlls() -> list[str]:
    """Register pip-installed CUDA runtime directories for this process only."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []
    registered: list[str] = []
    site_packages = [
        Path(entry)
        for entry in sys.path
        if entry.lower().replace("\\", "/").endswith("site-packages")
    ]
    for root in site_packages:
        for relative in (
            Path("nvidia/cublas/bin"),
            Path("nvidia/cudnn/bin"),
            Path("nvidia/cuda_nvrtc/bin"),
        ):
            directory = root / relative
            if not directory.is_dir():
                continue
            resolved = str(directory.resolve())
            if resolved in registered:
                continue
            _WINDOWS_DLL_HANDLES.append(os.add_dll_directory(resolved))
            registered.append(resolved)
    for filename in ("cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll"):
        for directory in registered:
            library = Path(directory) / filename
            if not library.is_file():
                continue
            resolved_library = str(library.resolve())
            if resolved_library not in _WINDOWS_DLL_FILES:
                try:
                    _WINDOWS_DLL_HANDLES.append(ctypes.WinDLL(resolved_library))
                except OSError as error:
                    raise RuntimeError(
                        f"Unable to load the local CUDA runtime library: {filename}"
                    ) from error
                _WINDOWS_DLL_FILES.add(resolved_library)
            break
    return registered


def speech_windows(
    diarization: DiarizationResult,
    audio_duration_sec: float,
    max_seconds: float = 18.0,
    overlap_seconds: float = 0.8,
    merge_gap_seconds: float = 0.6,
) -> list[tuple[float, float]]:
    intervals = merge_intervals(
        [(turn.start, turn.end) for turn in diarization.turns],
        gap=merge_gap_seconds,
    )
    windows: list[tuple[float, float]] = []
    for interval_start, interval_end in intervals:
        start = max(0.0, interval_start - 0.2)
        target_end = min(audio_duration_sec, interval_end + 0.2)
        while target_end - start > max_seconds:
            windows.append((start, start + max_seconds))
            start += max_seconds - overlap_seconds
        if target_end - start >= 0.35:
            windows.append((start, target_end))
    return windows


def speaker_windows(
    diarization: DiarizationResult,
    speaker: int,
    audio_duration_sec: float,
    *,
    max_seconds: float = 18.0,
    overlap_seconds: float = 0.6,
    merge_gap_seconds: float = 0.35,
    padding_seconds: float = 0.25,
) -> list[tuple[float, float]]:
    """Build padded decode windows around one diarized speaker's turns."""
    if max_seconds <= overlap_seconds or max_seconds <= 0:
        raise ValueError("max_seconds must be greater than overlap_seconds")
    if merge_gap_seconds < 0 or padding_seconds < 0:
        raise ValueError("speaker window gap and padding must be non-negative")
    intervals = merge_intervals(
        [
            (turn.start, turn.end)
            for turn in diarization.turns
            if turn.speaker == speaker
        ],
        gap=merge_gap_seconds,
    )
    windows: list[tuple[float, float]] = []
    for interval_start, interval_end in intervals:
        start = max(0.0, interval_start - padding_seconds)
        target_end = min(audio_duration_sec, interval_end + padding_seconds)
        while target_end - start > max_seconds:
            windows.append((start, start + max_seconds))
            start += max_seconds - overlap_seconds
        if target_end - start >= 0.35:
            windows.append((start, target_end))
    return windows


class WhisperTranscriber:
    def __init__(
        self,
        model_name: str = "turbo",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 16,
        resampler: str = "linear",
    ) -> None:
        if resampler not in {"linear", "swr"}:
            raise ValueError("resampler must be 'linear' or 'swr'")
        if device.lower().startswith("cuda"):
            configure_windows_cuda_dlls()
        from faster_whisper import WhisperModel

        self.model_name = model_name
        self.resampler = resampler
        self._model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    def _resample(self, signal, source_rate: int):
        if getattr(self, "resampler", "linear") == "swr":
            return resample_swr(signal, source_rate, 16000)
        return resample_linear(signal, source_rate, 16000)

    @staticmethod
    def _convert_segments(raw_segments, offset: float = 0.0) -> list[TranscriptSegment]:
        segments: list[TranscriptSegment] = []
        for segment in raw_segments:
            words = [
                Word(
                    start=round(offset + word.start, 3),
                    end=round(offset + word.end, 3),
                    text=word.word,
                    probability=round(word.probability, 4),
                )
                for word in (segment.words or [])
            ]
            text = "".join(word.text for word in words).strip() or segment.text.strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start=round(offset + segment.start, 3),
                    end=round(offset + segment.end, 3),
                    text=text,
                    avg_logprob=round(segment.avg_logprob, 4),
                    no_speech_prob=round(segment.no_speech_prob, 4),
                    words=words,
                )
            )
        return segments

    @staticmethod
    def _set_speaker(segments: list[TranscriptSegment], speaker: int) -> None:
        for segment in segments:
            for word in segment.words:
                word.speaker = speaker

    def _primary_options(self, context_prompt: str | None) -> dict:
        if os.environ.get("AZCALL_DECODE_PROFILE", "").strip().lower() == "plain":
            # Own fine-tuned checkpoints: n-gram bans and VAD/hallucination trimming corrupt
            # legitimately repeated call phrases and cut clip tails, so decode like the Gold eval.
            # The generic context prompt is dropped too: on Gold targeted v05 it costs the fine-tuned
            # soup model 4.6 points (61.4% -> 56.8% words); hotwords stay in the retry pass only.
            return {
                "language": "az",
                "beam_size": 5,
                "temperature": 0.0,
                "compression_ratio_threshold": 2.2,
                "condition_on_previous_text": False,
                "initial_prompt": None,
                "word_timestamps": True,
            }
        return {
            "language": "az",
            "beam_size": 5,
            "best_of": 5,
            "repetition_penalty": 1.05,
            "no_repeat_ngram_size": 3,
            "temperature": 0.0,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -0.9,
            "no_speech_threshold": 0.55,
            "condition_on_previous_text": True,
            "initial_prompt": context_prompt,
            "suppress_blank": True,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 350},
            "word_timestamps": True,
            "hallucination_silence_threshold": 1.0,
        }

    def _retry_options(self, hotwords: str | None) -> dict:
        return {
            "language": "az",
            "beam_size": 5,
            "best_of": 5,
            "repetition_penalty": 1.12,
            "no_repeat_ngram_size": 4,
            "temperature": 0.0,
            "compression_ratio_threshold": 2.1,
            "log_prob_threshold": -0.85,
            "no_speech_threshold": 0.5,
            "condition_on_previous_text": False,
            "suppress_blank": True,
            "vad_filter": False,
            "word_timestamps": True,
            "hallucination_silence_threshold": 0.8,
            "hotwords": hotwords,
        }

    def _channel_audio(self, audio_path: str | Path) -> list:
        decoded = decode_source_audio(audio_path)
        channels = []
        for speaker in range(decoded.channels):
            signal = decoded.samples[:, speaker].astype("float32") / 32768.0
            channels.append(self._resample(signal, decoded.sample_rate))
        return channels

    def _mono_audio(self, audio_path: str | Path):
        decoded = decode_source_audio(audio_path)
        signal = decoded.samples.astype("float32").mean(axis=1) / 32768.0
        return self._resample(signal, decoded.sample_rate)

    @staticmethod
    def _repair_evidence(
        primary_words: list[Word], candidate_words: list[Word]
    ) -> dict[str, float | int | bool]:
        from .quality import normalized_words, repetition_metrics

        def stats(words: list[Word]) -> tuple[float, float]:
            if not words:
                return 0.0, 1.0
            mean = sum(word.probability for word in words) / len(words)
            low_ratio = sum(word.probability < 0.55 for word in words) / len(words)
            return mean, low_ratio

        primary_mean, primary_low_ratio = stats(primary_words)
        candidate_mean, candidate_low_ratio = stats(candidate_words)
        primary_tokens = normalized_words("".join(word.text for word in primary_words))
        candidate_tokens = normalized_words("".join(word.text for word in candidate_words))
        agreement = SequenceMatcher(None, primary_tokens, candidate_tokens).ratio()
        repetition = repetition_metrics(candidate_tokens)
        primary_count = len(primary_words)
        candidate_count = len(candidate_words)
        plausible_length = (
            candidate_count >= max(1, round(primary_count * 0.35))
            and candidate_count <= max(6, round(primary_count * 2.5))
        )
        confidence_better = (
            candidate_mean >= primary_mean + 0.04
            and candidate_low_ratio <= max(0.0, primary_low_ratio - 0.05)
        ) or (
            candidate_mean >= primary_mean + 0.08
            and candidate_low_ratio <= primary_low_ratio
        )
        safe_candidate = (
            int(repetition["max_count"]) < 4
            and float(repetition["duplicate_ratio"]) < 0.08
        )
        accepted = bool(
            primary_count
            and candidate_count
            and plausible_length
            and confidence_better
            and agreement >= 0.45
            and safe_candidate
        )
        return {
            "accepted": accepted,
            "primary_words": primary_count,
            "candidate_words": candidate_count,
            "primary_mean_probability": round(primary_mean, 4),
            "candidate_mean_probability": round(candidate_mean, 4),
            "primary_low_confidence_ratio": round(primary_low_ratio, 4),
            "candidate_low_confidence_ratio": round(candidate_low_ratio, 4),
            "token_agreement": round(agreement, 4),
            "candidate_repetition_max": int(repetition["max_count"]),
        }

    @staticmethod
    def _merge_repaired_segments(
        primary: TranscriptPass, replacements: list[dict]
    ) -> list[TranscriptSegment]:
        retained: list[TranscriptSegment] = []

        def covered(word: Word) -> bool:
            duration = max(0.01, word.end - word.start)
            for replacement in replacements:
                speaker = replacement["speaker"]
                if speaker is not None and word.speaker != speaker:
                    continue
                intersection = max(
                    0.0,
                    min(word.end, replacement["end"])
                    - max(word.start, replacement["start"]),
                )
                if intersection >= min(0.04, duration / 2):
                    return True
            return False

        for segment in primary.segments:
            if not segment.words:
                overlaps_repair = any(
                    segment.end > replacement["start"]
                    and segment.start < replacement["end"]
                    for replacement in replacements
                )
                if not overlaps_repair:
                    retained.append(segment)
                continue
            run: list[Word] = []

            def flush() -> None:
                if not run:
                    return
                retained.append(
                    TranscriptSegment(
                        start=run[0].start,
                        end=run[-1].end,
                        text="".join(word.text for word in run).strip(),
                        avg_logprob=segment.avg_logprob,
                        no_speech_prob=segment.no_speech_prob,
                        words=list(run),
                    )
                )
                run.clear()

            for word in segment.words:
                if covered(word):
                    flush()
                else:
                    run.append(word)
            flush()

        repaired = [
            segment
            for replacement in replacements
            for segment in replacement["segments"]
        ]
        return sorted(retained + repaired, key=lambda segment: (segment.start, segment.end))

    def selective_repair(
        self,
        audio_path: str | Path,
        primary: TranscriptPass,
        regions: list[dict[str, float | int]],
        diarization: DiarizationResult,
        hotwords: str | None = None,
    ) -> TranscriptPass:
        """Re-decode only bounded weak-acoustic regions and accept conservative repairs."""
        started = time.time()
        options = self._retry_options(hotwords)
        stereo = diarization.strategy == "stereo_channels"
        sources = self._channel_audio(audio_path) if stereo else [self._mono_audio(audio_path)]
        replacements: list[dict] = []
        decisions: list[dict[str, float | int | bool | str | None]] = []
        decoded_audio_sec = 0.0
        language_probability = primary.language_probability

        for region in regions:
            start = max(0.0, float(region["start"]))
            end = min(primary.audio_duration_sec, float(region["end"]))
            if end - start < 0.25:
                continue
            if stereo:
                region_speakers = sorted(
                    {
                        word.speaker
                        for word in primary.words
                        if word.speaker is not None
                        and word.probability < 0.55
                        and word.end > start
                        and word.start < end
                    }
                )
                speakers: list[int | None] = region_speakers or list(range(len(sources)))
            else:
                speakers = [None]

            for speaker in speakers:
                source_index = int(speaker) if speaker is not None else 0
                chunk = sources[source_index][int(start * 16000) : int(end * 16000)]
                decoded_audio_sec += end - start
                primary_words = [
                    word
                    for word in primary.words
                    if word.end > start
                    and word.start < end
                    and (speaker is None or word.speaker == speaker)
                ]
                try:
                    raw_segments, info = self._model.transcribe(chunk, **options)
                    converted = self._convert_segments(raw_segments, offset=start)
                    language_probability = min(
                        language_probability, info.language_probability
                    )
                    if speaker is not None:
                        self._set_speaker(converted, speaker)
                    candidate_words = [
                        word
                        for segment in converted
                        for word in segment.words
                        if word.end > start - 0.15 and word.start < end + 0.15
                    ]
                    evidence = self._repair_evidence(primary_words, candidate_words)
                    decisions.append(
                        {
                            "start": round(start, 3),
                            "end": round(end, 3),
                            "speaker": speaker,
                            **evidence,
                        }
                    )
                    if evidence["accepted"]:
                        replacements.append(
                            {
                                "start": start,
                                "end": end,
                                "speaker": speaker,
                                "segments": converted,
                            }
                        )
                except Exception as error:
                    decisions.append(
                        {
                            "start": round(start, 3),
                            "end": round(end, 3),
                            "speaker": speaker,
                            "accepted": False,
                            "error": type(error).__name__,
                        }
                    )

        segments = (
            self._merge_repaired_segments(primary, replacements)
            if replacements
            else list(primary.segments)
        )
        return TranscriptPass(
            name="selective_repair",
            model=self.model_name,
            language=primary.language,
            language_probability=round(language_probability, 4),
            audio_duration_sec=primary.audio_duration_sec,
            speech_duration_sec=primary.speech_duration_sec,
            elapsed_sec=round(time.time() - started, 3),
            segments=segments,
            metadata={
                "regions_requested": len(regions),
                "region_decodes": len(decisions),
                "regions_accepted": len(replacements),
                "decoded_audio_sec": round(decoded_audio_sec, 3),
                "decisions": decisions,
            },
        )

    def primary(
        self,
        audio_path: str | Path,
        audio_duration_sec: float,
        speech_duration_sec: float,
        context_prompt: str | None,
        diarization: DiarizationResult | None = None,
    ) -> TranscriptPass:
        started = time.time()
        options = self._primary_options(context_prompt)
        segments: list[TranscriptSegment] = []
        language = "az"
        language_probability = 1.0
        if diarization is not None and diarization.strategy == "stereo_channels":
            for speaker, channel_audio in enumerate(self._channel_audio(audio_path)):
                raw_segments, info = self._model.transcribe(channel_audio, **options)
                converted = self._convert_segments(raw_segments)
                self._set_speaker(converted, speaker)
                segments.extend(converted)
                language = info.language
                language_probability = min(
                    language_probability, info.language_probability
                )
            segments.sort(key=lambda segment: (segment.start, segment.end))
        else:
            raw_segments, info = self._model.transcribe(str(audio_path), **options)
            segments = self._convert_segments(raw_segments)
            language = info.language
            language_probability = info.language_probability
        return TranscriptPass(
            name="primary",
            model=self.model_name,
            language=language,
            language_probability=round(language_probability, 4),
            audio_duration_sec=audio_duration_sec,
            speech_duration_sec=speech_duration_sec,
            elapsed_sec=round(time.time() - started, 3),
            segments=segments,
        )

    def retry(
        self,
        audio_path: str | Path,
        audio_duration_sec: float,
        speech_duration_sec: float,
        diarization: DiarizationResult,
        hotwords: str | None = None,
    ) -> TranscriptPass:
        from faster_whisper import decode_audio

        started = time.time()
        accepted: list[TranscriptSegment] = []
        language_probability = 1.0
        options = self._retry_options(hotwords)
        if diarization.strategy == "stereo_channels":
            channel_sources = self._channel_audio(audio_path)
            speaker_ids = sorted(diarization.speaker_durations_sec)
        else:
            channel_sources = [decode_audio(str(audio_path), sampling_rate=16000)]
            speaker_ids = [None]

        for channel_index, speaker in enumerate(speaker_ids):
            audio = channel_sources[channel_index]
            if speaker is None:
                speaker_diarization = diarization
            else:
                speaker_turns = [
                    turn for turn in diarization.turns if turn.speaker == speaker
                ]
                speaker_diarization = DiarizationResult(
                    sample_rate_hz=diarization.sample_rate_hz,
                    turns=speaker_turns,
                    speaker_durations_sec={
                        speaker: diarization.speaker_durations_sec.get(speaker, 0.0)
                    },
                    overlap_intervals=[],
                    overlap_duration_sec=0.0,
                    strategy="stereo_channels",
                )
            windows = speech_windows(speaker_diarization, audio_duration_sec)
            accepted_until = -1.0
            for start, end in windows:
                chunk = audio[int(start * 16000) : int(end * 16000)]
                raw_segments, info = self._model.transcribe(chunk, **options)
                language_probability = min(
                    language_probability, info.language_probability
                )
                converted = self._convert_segments(raw_segments, offset=start)
                if speaker is not None:
                    self._set_speaker(converted, speaker)
                for segment in converted:
                    if segment.end <= accepted_until - 0.15:
                        continue
                    filtered_words = [
                        word for word in segment.words if word.end > accepted_until - 0.15
                    ]
                    if filtered_words:
                        segment.words = filtered_words
                        segment.text = "".join(
                            word.text for word in filtered_words
                        ).strip()
                    if not segment.text:
                        continue
                    accepted.append(segment)
                    accepted_until = max(accepted_until, segment.end)

        accepted.sort(key=lambda segment: (segment.start, segment.end))

        return TranscriptPass(
            name="retry",
            model=self.model_name,
            language="az",
            language_probability=round(language_probability, 4),
            audio_duration_sec=audio_duration_sec,
            speech_duration_sec=speech_duration_sec,
            elapsed_sec=round(time.time() - started, 3),
            segments=accepted,
        )

    def speaker_conditioned(
        self,
        audio_path: str | Path,
        audio_duration_sec: float,
        speech_duration_sec: float,
        diarization: DiarizationResult,
        hotwords: str | None = None,
        max_window_sec: float = 18.0,
        merge_gap_sec: float = 0.35,
        padding_sec: float = 0.25,
    ) -> TranscriptPass:
        """Experimental mono decode conditioned on diarized speaker windows.

        Each speaker's windows are decoded independently. Words are retained only
        when that speaker has strictly more diarized time under the word than any
        other speaker. Ambiguous overlap words fail closed instead of being
        duplicated across roles.
        """
        if diarization.strategy == "stereo_channels":
            raise ValueError("Speaker-conditioned mono decode is not used for stereo")
        started = time.time()
        audio = self._mono_audio(audio_path)
        options = self._retry_options(hotwords)
        accepted: list[TranscriptSegment] = []
        language_probability = 1.0
        window_count = 0
        decoded_audio_sec = 0.0
        ambiguous_words = 0

        for speaker in sorted(diarization.speaker_durations_sec):
            accepted_until = -1.0
            for start, end in speaker_windows(
                diarization,
                speaker,
                audio_duration_sec,
                max_seconds=max_window_sec,
                merge_gap_seconds=merge_gap_sec,
                padding_seconds=padding_sec,
            ):
                window_count += 1
                decoded_audio_sec += end - start
                chunk = audio[int(start * 16000) : int(end * 16000)]
                raw_segments, info = self._model.transcribe(chunk, **options)
                language_probability = min(
                    language_probability, info.language_probability
                )
                converted = self._convert_segments(raw_segments, offset=start)
                for segment in converted:
                    filtered: list[Word] = []
                    for word in segment.words:
                        if word.end <= accepted_until - 0.15:
                            continue
                        speaker_scores: dict[int, float] = {}
                        for turn in diarization.turns:
                            if turn.end <= word.start:
                                continue
                            if turn.start >= word.end:
                                break
                            score = max(
                                0.0,
                                min(word.end, turn.end)
                                - max(word.start, turn.start),
                            )
                            speaker_scores[turn.speaker] = (
                                speaker_scores.get(turn.speaker, 0.0) + score
                            )
                        target_score = speaker_scores.get(speaker, 0.0)
                        other_score = max(
                            (
                                score
                                for candidate, score in speaker_scores.items()
                                if candidate != speaker
                            ),
                            default=0.0,
                        )
                        if target_score <= 0.0 or target_score <= other_score:
                            ambiguous_words += 1
                            continue
                        word.speaker = speaker
                        word.overlap = other_score > 0.0
                        filtered.append(word)
                    if not filtered:
                        continue
                    segment.words = filtered
                    segment.start = filtered[0].start
                    segment.end = filtered[-1].end
                    segment.text = "".join(word.text for word in filtered).strip()
                    accepted.append(segment)
                    accepted_until = max(accepted_until, segment.end)

        accepted.sort(key=lambda segment: (segment.start, segment.end))
        return TranscriptPass(
            name="speaker_conditioned",
            model=self.model_name,
            language="az",
            language_probability=round(language_probability, 4),
            audio_duration_sec=audio_duration_sec,
            speech_duration_sec=speech_duration_sec,
            elapsed_sec=round(time.time() - started, 3),
            segments=accepted,
            metadata={
                "experimental": True,
                "speaker_conditioned": True,
                "window_count": window_count,
                "decoded_audio_sec": round(decoded_audio_sec, 3),
                "ambiguous_words_excluded": ambiguous_words,
                "max_window_sec": max_window_sec,
                "merge_gap_sec": merge_gap_sec,
                "padding_sec": padding_sec,
                "auto_promotion_allowed": False,
            },
        )
