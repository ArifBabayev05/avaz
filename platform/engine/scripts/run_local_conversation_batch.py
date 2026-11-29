from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from azcall.pipeline import AzCallPipeline, PipelineConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--segmentation-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--diarization-threads", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads((args.packet / "tasks.json").read_text(encoding="utf-8"))
    selected = set(args.calls or [call["call_id"] for call in manifest["calls"]])
    pipeline = AzCallPipeline(
        PipelineConfig(
            segmentation_model=args.segmentation_model,
            embedding_model=args.embedding_model,
            whisper_model=args.model,
            device="cpu",
            compute_type="int8",
            resampler="swr",
            cpu_threads=args.cpu_threads,
            diarization_threads=args.diarization_threads,
            require_verified_roles=True,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for call in manifest["calls"]:
        if call["call_id"] not in selected:
            continue
        started = time.perf_counter()
        result = pipeline.process(args.packet / call["audio_file"])
        output = args.output_dir / f"{call['call_id']}.json"
        output.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append(
            {
                "call_id": call["call_id"],
                "output": str(output),
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "word_count": sum(
                    len(segment.words) for segment in result.transcript.segments
                ),
                "quality_score": result.quality.score,
                "quality_decision": result.quality.decision,
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    print(json.dumps({"calls": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
