from __future__ import annotations

import argparse
import json
from pathlib import Path


def _accuracy(error_rate: float) -> float:
    return round(max(0.0, min(1.0, 1.0 - float(error_rate))), 10)


def build_public_private_calibration(
    metrics: dict, *, model_label: str, written_reference_words: int
) -> dict:
    if metrics.get("private") is not True:
        raise ValueError("Private calibration source must be marked private")
    if written_reference_words <= 0:
        raise ValueError("Written reference word count must be positive")
    aggregate = metrics.get("aggregate", {})
    calls = metrics.get("calls", [])
    call_count = int(aggregate.get("call_count", -1))
    if call_count <= 0 or len(calls) != call_count:
        raise ValueError("Private calibration call coverage is incomplete")

    total_errors = 0
    total_reference_words = 0
    non_overlap_errors = 0
    non_overlap_reference_words = 0
    clear_speech_errors = 0
    clear_speech_reference_words = 0
    coarse_timing_excluded_sec = 0.0
    for call in calls:
        call_metrics = call.get("metrics", {})
        errors = call_metrics.get("word_errors", {})
        total_errors += sum(
            int(errors.get(name, 0))
            for name in ("substitutions", "deletions", "insertions")
        )
        total_reference_words += int(errors.get("reference_words", 0))
        diarization = call_metrics.get("diarization", {})
        if isinstance(diarization, dict):
            coarse_timing_excluded_sec += float(
                diarization.get("coarse_timing_excluded_sec", 0.0)
            )
        non_overlap = call_metrics.get("non_overlap_word_errors")
        if non_overlap is None:
            if int(
                call.get("metrics", {}).get("non_overlap_reference_words", 0)
            ) != 0:
                raise ValueError(
                    "Private calibration has inconsistent non-overlap word errors"
                )
            continue
        if not isinstance(non_overlap, dict):
            raise ValueError("Private calibration is missing non-overlap word errors")
        non_overlap_errors += sum(
            int(non_overlap.get(name, 0))
            for name in ("substitutions", "deletions", "insertions")
        )
        non_overlap_reference_words += int(
            non_overlap.get("reference_words", 0)
        )
        clear_speech = call.get("metrics", {}).get("clear_speech_word_errors")
        if clear_speech is None:
            if int(
                call.get("metrics", {}).get("clear_speech_reference_words", 0)
            ) != 0:
                raise ValueError(
                    "Private calibration has inconsistent clear-speech word errors"
                )
            continue
        if not isinstance(clear_speech, dict):
            raise ValueError("Private calibration is missing clear-speech word errors")
        clear_speech_errors += sum(
            int(clear_speech.get(name, 0))
            for name in ("substitutions", "deletions", "insertions")
        )
        clear_speech_reference_words += int(
            clear_speech.get("reference_words", 0)
        )
    expected_words = int(aggregate.get("total_reference_words", -1))
    if total_reference_words <= 0 or total_reference_words != expected_words:
        raise ValueError("Private calibration reference totals are inconsistent")
    if non_overlap_reference_words <= 0:
        raise ValueError("Private calibration has no non-overlap reference words")
    if clear_speech_reference_words <= 0:
        raise ValueError("Private calibration has no clear-speech reference words")

    aggregate_metrics = aggregate.get("metrics", {})
    micro_speaker_accuracy = aggregate.get(
        "micro_speaker_attributed_word_accuracy"
    )
    micro_numeric_accuracy = aggregate.get("micro_numeric_entity_accuracy")
    if not isinstance(micro_speaker_accuracy, (int, float)):
        raise ValueError(
            "Private calibration is missing micro speaker-attributed accuracy"
        )
    if not isinstance(micro_numeric_accuracy, (int, float)):
        raise ValueError("Private calibration is missing micro numeric accuracy")
    return {
        "summary": {
            "dataset": "Owner-reviewed targeted call-center hard set",
            "evaluation_scope": metrics.get("evaluation_scope"),
            "model": model_label,
            "clip_count": call_count,
            "scored_audio_sec": round(
                float(aggregate.get("total_scored_speech_sec", 0.0)), 3
            ),
            "coarse_timing_excluded_sec": round(coarse_timing_excluded_sec, 3),
            "precise_overlap_timing_call_count": int(
                aggregate_metrics.get("overlap_recall", {}).get("count", 0)
            ),
            "reference_words": written_reference_words,
            "reference_evaluation_tokens": total_reference_words,
            "gold_standard": metrics.get("gold_standard"),
            "status": "diagnostic_only",
        },
        "metrics": {
            "micro_word_accuracy": round(
                1.0 - total_errors / total_reference_words, 10
            ),
            "micro_speaker_attributed_accuracy": round(
                float(micro_speaker_accuracy), 10
            ),
            "micro_numeric_accuracy": round(float(micro_numeric_accuracy), 10),
            "median_word_accuracy": _accuracy(
                aggregate_metrics["wer"]["median"]
            ),
            "median_speaker_attributed_accuracy": _accuracy(
                aggregate_metrics["speaker_attributed_wer"]["median"]
            ),
            "micro_non_overlap_word_accuracy": round(
                1.0 - non_overlap_errors / non_overlap_reference_words, 10
            ),
            "median_non_overlap_word_accuracy": _accuracy(
                aggregate_metrics["non_overlap_wer"]["median"]
            ),
            "micro_clear_speech_word_accuracy": round(
                1.0 - clear_speech_errors / clear_speech_reference_words, 10
            ),
            "median_clear_speech_word_accuracy": _accuracy(
                aggregate_metrics["clear_speech_wer"]["median"]
            ),
            "median_non_overlap_role_accuracy": _accuracy(
                aggregate_metrics["non_overlap_diarization_error_rate"]["median"]
            ),
            "mean_overlap_word_accuracy": _accuracy(
                aggregate_metrics["overlap_wer"]["mean"]
            ),
            "mean_precise_overlap_recall": _accuracy(
                1.0 - aggregate_metrics["overlap_recall"]["mean"]
            )
            if aggregate_metrics.get("overlap_recall", {}).get("mean") is not None
            else None,
            "mean_numeric_accuracy": _accuracy(
                aggregate_metrics["numeric_entity_error_rate"]["mean"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build transcript-free public owner-Gold calibration metrics"
    )
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--written-reference-words", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    public = build_public_private_calibration(
        source,
        model_label=args.model_label,
        written_reference_words=args.written_reference_words,
    )
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    print(json.dumps(public["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
