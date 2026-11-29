from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.separation import SepformerSeparation


def _write_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1.0:
        samples = samples / peak
    pcm16 = np.clip(np.rint(samples * 32767), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm16.tobytes())


def separate(
    *,
    model_source: str,
    model_dir: Path,
    audio_files: list[Path],
    output_dir: Path,
    sample_rate: int,
    chunks: list[tuple[float, float]] | None = None,
    chunks_by_stem: dict[str, list[tuple[float, float]]] | None = None,
    chunk_boundary_source: str = "full_audio",
    masknet_checkpoint: Path | None = None,
) -> dict:
    started = time.perf_counter()
    model = SepformerSeparation.from_hparams(
        source=model_source,
        savedir=str(model_dir),
        run_opts={"device": "cpu"},
    )
    if masknet_checkpoint is not None:
        checkpoint = torch.load(
            masknet_checkpoint, map_location="cpu", weights_only=True
        )
        model.mods.masknet.load_state_dict(checkpoint["masknet"], strict=True)
    model_load_sec = time.perf_counter() - started
    rows: list[dict] = []
    for audio_file in audio_files:
        item_started = time.perf_counter()
        call_dir = output_dir / audio_file.stem
        source, source_sample_rate = sf.read(str(audio_file), dtype="float32")
        if source.ndim == 2:
            source = np.mean(source, axis=1)
        if source_sample_rate != sample_rate:
            raise ValueError(
                f"Expected {sample_rate} Hz input, got {source_sample_rate} Hz"
            )
        if chunks_by_stem is not None:
            windows = chunks_by_stem.get(audio_file.stem, [])
        else:
            windows = chunks or [(0.0, len(source) / sample_rate)]
        chunk_rows: list[dict] = []
        for chunk_index, (start_sec, end_sec) in enumerate(windows, start=1):
            start_sample = max(0, round(start_sec * sample_rate))
            end_sample = min(len(source), round(end_sec * sample_rate))
            if end_sample <= start_sample:
                raise ValueError(f"Invalid chunk {start_sec}:{end_sec}")
            mixture = torch.from_numpy(source[start_sample:end_sample]).unsqueeze(0)
            with torch.inference_mode():
                estimated = model.separate_batch(mixture)
                estimated = estimated / estimated.abs().amax(
                    dim=1, keepdim=True
                ).clamp_min(1e-8)
            channels = estimated.detach().cpu().numpy()
            if channels.ndim != 3 or channels.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected separator output shape: {channels.shape}"
                )
            channels = channels[0]
            if channels.shape[0] < channels.shape[1] and channels.shape[0] <= 4:
                channels = channels.T
            if channels.shape[1] != 2:
                raise RuntimeError(
                    f"Expected two separated sources, got {channels.shape}"
                )
            outputs: list[str] = []
            for source_index in range(2):
                output_file = (
                    call_dir
                    / f"chunk_{chunk_index:02d}_source_{source_index + 1}.wav"
                )
                _write_pcm16(output_file, channels[:, source_index], sample_rate)
                outputs.append(str(output_file))
            chunk_rows.append(
                {
                    "start_sec": round(start_sample / sample_rate, 3),
                    "end_sec": round(end_sample / sample_rate, 3),
                    "outputs": outputs,
                }
            )
        rows.append(
            {
                "audio_file": str(audio_file),
                "chunks": chunk_rows,
                "separation_sec": round(time.perf_counter() - item_started, 3),
                "audio_duration_sec": round(len(source) / sample_rate, 3),
            }
        )
    result = {
        "model_source": model_source,
        "sample_rate": sample_rate,
        "model_load_sec": round(model_load_sec, 3),
        "device": "cpu",
        "oracle_chunk_boundaries": chunk_boundary_source == "oracle_gold",
        "chunk_boundary_source": chunk_boundary_source,
        "masknet_checkpoint": (
            str(masknet_checkpoint) if masknet_checkpoint is not None else None
        ),
        "files": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "separation-manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _oracle_pair_windows(gold_dir: Path) -> dict[str, list[tuple[float, float]]]:
    """Build research-only pair windows from synthetic gold annotations."""
    result: dict[str, list[tuple[float, float]]] = {}
    for gold_path in sorted(gold_dir.glob("*.json")):
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        segments = sorted(
            gold.get("segments", []),
            key=lambda segment: (float(segment["start"]), float(segment["end"])),
        )
        if segments and all("turn_index" in segment for segment in segments):
            grouped: dict[int, list[dict]] = {}
            for segment in segments:
                grouped.setdefault(int(segment["turn_index"]), []).append(segment)
            turns = [grouped[index] for index in sorted(grouped)]
        else:
            turns = [[segment] for segment in segments]
        if len(turns) % 2:
            raise ValueError(f"Expected an even number of turns in {gold_path}")
        windows: list[tuple[float, float]] = []
        for index in range(0, len(turns), 2):
            pair = turns[index] + turns[index + 1]
            windows.append(
                (
                    min(float(segment["start"]) for segment in pair),
                    max(float(segment["end"]) for segment in pair),
                )
            )
        result[gold_path.stem] = windows
    return result


def _detected_overlap_windows(
    predictions_dir: Path, *, context_sec: float
) -> dict[str, list[tuple[float, float]]]:
    if context_sec <= 0:
        raise ValueError("Detected overlap context must be positive")
    result: dict[str, list[tuple[float, float]]] = {}
    for prediction_path in sorted(predictions_dir.glob("*.json")):
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        intervals: list[tuple[float, float]] = []
        for raw in prediction.get("diarization", {}).get("overlap_intervals", []):
            if isinstance(raw, dict):
                start, end = raw.get("start"), raw.get("end")
            else:
                try:
                    start, end = raw
                except (TypeError, ValueError):
                    continue
            try:
                expanded = (
                    max(0.0, float(start) - context_sec),
                    float(end) + context_sec,
                )
            except (TypeError, ValueError):
                continue
            if expanded[1] > expanded[0]:
                intervals.append(expanded)
        merged: list[tuple[float, float]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        result[prediction_path.stem] = merged
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument(
        "--model-source",
        default="speechbrain/resepformer-wsj02mix",
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=8000)
    parser.add_argument("--masknet-checkpoint", type=Path)
    parser.add_argument(
        "--oracle-gold-dir",
        type=Path,
        help=(
            "Research only: derive a separate window for each adjacent gold turn "
            "pair. Results are not production eligible."
        ),
    )
    parser.add_argument(
        "--detected-overlap-dir",
        type=Path,
        help="Build production-like chunks from detected overlap intervals.",
    )
    parser.add_argument("--detected-context-sec", type=float, default=4.0)
    parser.add_argument(
        "--chunk",
        action="append",
        default=[],
        metavar="START:END",
        help="Separate this time interval independently; may be repeated",
    )
    args = parser.parse_args()
    chunks: list[tuple[float, float]] = []
    for raw_chunk in args.chunk:
        start, separator, end = raw_chunk.partition(":")
        if not separator:
            parser.error(f"Invalid --chunk value: {raw_chunk}")
        chunks.append((float(start), float(end)))
    selected_chunk_sources = sum(
        bool(value)
        for value in (chunks, args.oracle_gold_dir, args.detected_overlap_dir)
    )
    if selected_chunk_sources > 1:
        parser.error(
            "--chunk, --oracle-gold-dir, and --detected-overlap-dir are mutually exclusive"
        )
    if args.oracle_gold_dir is not None:
        chunks_by_stem = _oracle_pair_windows(args.oracle_gold_dir.resolve())
        chunk_boundary_source = "oracle_gold"
    elif args.detected_overlap_dir is not None:
        chunks_by_stem = _detected_overlap_windows(
            args.detected_overlap_dir.resolve(),
            context_sec=args.detected_context_sec,
        )
        chunk_boundary_source = "detected_overlap"
    else:
        chunks_by_stem = None
        chunk_boundary_source = "explicit_chunks" if chunks else "full_audio"
    result = separate(
        model_source=args.model_source,
        model_dir=args.model_dir,
        audio_files=args.audio,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        chunks=chunks or None,
        chunks_by_stem=chunks_by_stem,
        chunk_boundary_source=chunk_boundary_source,
        masknet_checkpoint=args.masknet_checkpoint,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
