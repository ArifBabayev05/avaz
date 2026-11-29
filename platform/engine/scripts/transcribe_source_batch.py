from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from azcall.audio import decode_audio
from azcall.transcription import WhisperTranscriber


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preserve-parent", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()

    started = time.perf_counter()
    transcriber = WhisperTranscriber(
        model_name=args.model,
        device="cpu",
        compute_type="int8",
        cpu_threads=args.cpu_threads,
        resampler="swr",
    )
    model_load_sec = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for audio_file in args.audio:
        decoded = decode_audio(audio_file)
        duration = len(decoded.samples) / decoded.sample_rate
        prediction = transcriber.primary(
            audio_file,
            audio_duration_sec=duration,
            speech_duration_sec=duration,
            context_prompt=None,
        )
        output = args.output_dir
        if args.preserve_parent:
            output = output / audio_file.parent.name
        output.mkdir(parents=True, exist_ok=True)
        output = output / f"{audio_file.stem}.json"
        output.write_text(
            json.dumps(asdict(prediction), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append(
            {
                "audio_file": str(audio_file),
                "output": str(output),
                "word_count": sum(len(segment.words) for segment in prediction.segments),
                "elapsed_sec": prediction.elapsed_sec,
            }
        )
    print(
        json.dumps(
            {
                "model": args.model,
                "model_load_sec": round(model_load_sec, 3),
                "files": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
