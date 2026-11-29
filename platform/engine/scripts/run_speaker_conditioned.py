from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from azcall.speaker_experiment import run_speaker_experiment
from azcall.transcription import WhisperTranscriber


DEFAULT_HOTWORDS = (
    "müraciət, filial, əməliyyat, müqavilə, balans, ödəniş, kredit, taksit"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run opt-in speaker-conditioned ASR against existing diarization"
    )
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+", type=int, required=True)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--resampler", choices=("linear", "swr"), default="linear")
    parser.add_argument("--hotwords", default=DEFAULT_HOTWORDS)
    parser.add_argument("--max-window-sec", type=float, default=18.0)
    parser.add_argument("--merge-gap-sec", type=float, default=0.35)
    parser.add_argument("--padding-sec", type=float, default=0.25)
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading local ASR model for speaker-conditioned experiment...", flush=True)
    transcriber = WhisperTranscriber(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        resampler=args.resampler,
    )
    summaries: list[dict] = []
    started = time.time()
    for call_number in args.calls:
        call_id = f"call_{call_number:02d}"
        baseline_path = baseline_dir / f"{call_id}.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        audio_path = baseline.get("audio", {}).get("path")
        if not audio_path:
            raise ValueError(f"Baseline {call_id} has no local audio path")
        print(f"Processing {call_id}...", flush=True)
        call_started = time.time()
        result = run_speaker_experiment(
            transcriber,
            audio_path,
            baseline,
            hotwords=args.hotwords,
            max_window_sec=args.max_window_sec,
            merge_gap_sec=args.merge_gap_sec,
            padding_sec=args.padding_sec,
        )
        (output_dir / f"{call_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        comparison = result["experimental_comparison"]
        summaries.append(
            {
                "id": call_id,
                "decision": result["quality"]["decision"],
                "role_confidence": result["role_confidence"],
                "elapsed_sec": round(time.time() - call_started, 3),
                "asr_elapsed_sec": result["transcript"]["elapsed_sec"],
                "word_count": comparison["metrics"]["secondary_word_count"],
                "token_agreement": comparison["metrics"]["token_agreement"],
                "role_token_agreement": comparison["metrics"][
                    "role_token_agreement"
                ],
                "numeric_exact": comparison["metrics"]["numeric_exact"],
                "metadata": result["transcript"]["metadata"],
            }
        )
        (output_dir / "summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "experimental": True,
                    "auto_promotion_allowed": False,
                    "elapsed_sec": round(time.time() - started, 3),
                    "calls": summaries,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Finished {call_id}: {result['quality']['decision']} / "
            f"agreement={comparison['metrics']['token_agreement']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
