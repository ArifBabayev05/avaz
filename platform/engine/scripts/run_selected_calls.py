from __future__ import annotations

import argparse
import json
import time
import wave
from dataclasses import asdict
from pathlib import Path

from azcall.pipeline import AzCallPipeline, PipelineConfig


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def discover_calls(
    sounds_dir: Path,
    benchmark_path: Path,
    tolerance_sec: float = 0.05,
) -> dict[int, Path]:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    expected = {
        int(call["id"].split("_")[-1]): float(call["duration_sec"])
        for call in benchmark["calls"]
    }
    available = {
        path.resolve(): wav_duration(path)
        for path in sounds_dir.glob("*.wav")
        if path.is_file()
    }
    resolved: dict[int, Path] = {}
    used: set[Path] = set()
    for call_number, expected_duration in sorted(expected.items()):
        candidates = sorted(
            (
                (abs(duration - expected_duration), path)
                for path, duration in available.items()
                if path not in used
            ),
            key=lambda candidate: candidate[0],
        )
        if not candidates or candidates[0][0] > tolerance_sec:
            raise FileNotFoundError(
                f"No WAV in {sounds_dir} matches call_{call_number:02d} "
                f"({expected_duration:.3f}s within {tolerance_sec:.3f}s)"
            )
        difference, path = candidates[0]
        tied = [candidate for candidate in candidates if candidate[0] == difference]
        if len(tied) > 1:
            raise ValueError(
                f"Multiple WAV files match call_{call_number:02d} equally"
            )
        resolved[call_number] = path
        used.add(path)
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+", type=int, required=True)
    parser.add_argument("--sounds-dir", default="sounds")
    parser.add_argument("--benchmark", default="public/data/benchmark.json")
    parser.add_argument("--force-retry", action="store_true")
    parser.add_argument("--selective-repair", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--fallback-model")
    parser.add_argument("--resampler", choices=("linear", "swr"), default="linear")
    parser.add_argument("--context-prompt")
    parser.add_argument("--hotwords")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    call_paths = discover_calls(
        (root / args.sounds_dir).resolve(),
        (root / args.benchmark).resolve(),
    )
    unknown_calls = sorted(set(args.calls) - set(call_paths))
    if unknown_calls:
        raise ValueError(f"Unknown call numbers: {unknown_calls}")
    config = PipelineConfig(
        segmentation_model=str(root / "work/diar-models/segmentation.onnx"),
        embedding_model=str(root / "work/diar-models/speaker-embedding.onnx"),
        force_retry=args.force_retry,
        enable_selective_repair=args.selective_repair,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        whisper_model=args.model,
        fallback_whisper_model=args.fallback_model,
        resampler=args.resampler,
    )
    if args.context_prompt is not None:
        config.context_prompt = args.context_prompt or None
    if args.hotwords is not None:
        config.hotwords = args.hotwords or None
    print("Loading local diarization and ASR models...", flush=True)
    pipeline = AzCallPipeline(config)

    summaries: list[dict] = []
    started = time.time()
    for call_number in args.calls:
        audio_path = call_paths[call_number]
        print(f"Processing call_{call_number:02d}...", flush=True)
        call_started = time.time()
        result = pipeline.process(audio_path)
        result_dict = result.to_dict()
        result_path = output_dir / f"call_{call_number:02d}.json"
        result_path.write_text(
            json.dumps(result_dict, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary = {
            "id": f"call_{call_number:02d}",
            "source_id": result.source_id,
            "selected_pass": result.selected_pass,
            "decision": result.quality.decision,
            "score": result.quality.score,
            "critical": [
                finding.code
                for finding in result.quality.findings
                if finding.severity == "critical"
            ],
            "warnings": [
                finding.code
                for finding in result.quality.findings
                if finding.severity == "warning"
            ],
            "attempts": result_dict["attempts"],
            "elapsed_sec": round(time.time() - call_started, 3),
        }
        summaries.append(summary)
        (output_dir / "summary.json").write_text(
            json.dumps(
                {
                    "pipeline_version": result.pipeline_version,
                    "config": asdict(config),
                    "requested_calls": args.calls,
                    "elapsed_sec": round(time.time() - started, 3),
                    "calls": summaries,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Finished call_{call_number:02d}: {result.selected_pass} / "
            f"{result.quality.decision} / {result.quality.score}",
            flush=True,
        )


if __name__ == "__main__":
    main()
