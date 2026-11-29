from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.legacy import load_legacy_transcript
from azcall.models import Word
from azcall.quality import QualityGate
from azcall.roles import role_confidence
from azcall.uncertainty import confidence_regions


def report_dict(report) -> dict:
    return {
        "decision": report.decision,
        "score": report.score,
        "critical": [
            finding.code for finding in report.findings if finding.severity == "critical"
        ],
        "warnings": [
            finding.code for finding in report.findings if finding.severity == "warning"
        ],
        "metrics": report.metrics,
    }


def rank(report) -> tuple:
    repetition = report.metrics["repetition"]
    return (
        -len(report_dict(report)["critical"]),
        -int(repetition["max_count"]),
        -float(repetition["duplicate_ratio"]),
        report.score,
    )


HARD_FAILURE_CODES = {
    "REPETITION_HALLUCINATION",
    "SEGMENT_REPETITION",
    "LOW_LEXICAL_ENTROPY",
    "PROMPT_LEAKAGE",
    "TRANSCRIPT_OVERRUN",
}


def normalize_live_attempt(attempt: dict) -> dict:
    critical = list(attempt.get("critical_codes", []))
    warnings = list(attempt.get("warning_codes", []))
    raw_role_scores = attempt.get("role_scores", {})
    parsed_role_scores = {
        int(speaker): float(score) for speaker, score in raw_role_scores.items()
    }
    resolved_role_confidence = (
        float(attempt["role_confidence"])
        if attempt.get("role_confidence") is not None
        else role_confidence(parsed_role_scores)
    )
    if parsed_role_scores and resolved_role_confidence < 0.55:
        warnings.append("ROLE_ATTRIBUTION_UNCERTAIN")
    has_hard_failure = any(code in HARD_FAILURE_CODES for code in critical)
    if attempt["name"] == "primary" and has_hard_failure:
        decision = "retry_required"
    elif critical or len(warnings) >= 2:
        decision = "review_required"
    else:
        decision = "accepted"
    return {
        "name": attempt["name"],
        "decision": decision,
        "score": attempt["quality_score"],
        "critical": critical,
        "warnings": warnings,
        "metrics": attempt["metrics"],
        "role_confidence": resolved_role_confidence,
    }


def apply_overlap_gate(attempt: dict, overlap_ratio: float) -> None:
    if overlap_ratio >= 0.18:
        if "HIGH_SPEAKER_OVERLAP" not in attempt["critical"]:
            attempt["critical"].append("HIGH_SPEAKER_OVERLAP")
    elif overlap_ratio >= 0.08:
        if "HIGH_SPEAKER_OVERLAP" not in attempt["warnings"]:
            attempt["warnings"].append("HIGH_SPEAKER_OVERLAP")
    attempt["metrics"]["overlap_speech_ratio"] = round(overlap_ratio, 4)
    hard_failure = any(code in HARD_FAILURE_CODES for code in attempt["critical"])
    if attempt["name"] == "primary" and hard_failure:
        attempt["decision"] = "retry_required"
    elif attempt["critical"] or len(attempt["warnings"]) >= 2:
        attempt["decision"] = "review_required"
    else:
        attempt["decision"] = "accepted"


def live_attempt_rank(attempt: dict) -> tuple:
    repetition = attempt["metrics"]["repetition"]
    hard_count = sum(code in HARD_FAILURE_CODES for code in attempt["critical"])
    mean_probability = attempt["metrics"].get("mean_word_probability")
    return (
        -hard_count,
        -len(attempt["critical"]),
        -int(repetition["max_count"]),
        -float(attempt["metrics"].get("low_confidence_word_ratio", 1.0)),
        float(mean_probability) if mean_probability is not None else 0.0,
        -float(repetition["duplicate_ratio"]),
        float(attempt["score"]),
    )


def public_safe_result(result: dict) -> dict:
    public = copy.deepcopy(result)
    for call in public["calls"]:
        quality_blocks = [
            call["baseline_quality"],
            call["selected_quality"],
            *call["attempts"],
        ]
        for quality in quality_blocks:
            repetition = quality.get("metrics", {}).get("repetition")
            if repetition is not None:
                repetition["top"] = [
                    {"count": item.get("count", 0)} for item in repetition.get("top", [])
                ]
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--public-output")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    diar_dir = root / "work/batch-analysis/diarization"
    transcript_dir = root / "work/batch-analysis/transcripts"
    gate = QualityGate()

    retry_files = {
        1: transcript_dir / "01_Xuraman_robust_retry.json",
        6: transcript_dir / "06_call_robust_retry.json",
    }
    calls: list[dict] = []
    for diar_path in sorted(diar_dir.glob("[0-9][0-9]_*.json")):
        call_number = int(diar_path.name[:2])
        call_id = f"call_{call_number:02d}"
        diar = json.loads(diar_path.read_text(encoding="utf-8"))
        primary_path = next(transcript_dir.glob(f"{call_number:02d}_*_transcript.json"))
        speech_duration = float(diar["diarized_speech_sec"])
        primary = load_legacy_transcript(primary_path, speech_duration, "primary")
        primary_report = gate.evaluate(primary, "primary")
        attempts = [{"name": "primary", **report_dict(primary_report)}]
        selected_name = "primary"
        selected_report = primary_report

        if call_number in retry_files:
            retry = load_legacy_transcript(
                retry_files[call_number], speech_duration, "retry"
            )
            retry_report = gate.evaluate(retry, "retry")
            attempts.append({"name": "retry", **report_dict(retry_report)})
            if rank(retry_report) > rank(primary_report):
                selected_name = "retry"
                selected_report = retry_report

        calls.append(
            {
                "id": call_id,
                "duration_sec": float(diar["duration_sec"]),
                "speech_duration_sec": speech_duration,
                "sample_rate_hz": int(diar["sample_rate_hz"]),
                "channels": int(diar["channels"]),
                "level_separation_db": float(diar["rough_level_separation_db"]),
                "overlap_sec": float(diar["overlap_duration_sec"]),
                "overlap_pct": float(diar["overlap_pct_of_call"]),
                "selected_pass": selected_name,
                "baseline_quality": report_dict(primary_report),
                "selected_quality": report_dict(selected_report),
                "attempts": attempts,
                "benchmark_source": "exploratory_baseline",
            }
        )

    # First exploratory sample (Fatima) predates the batch JSON schema.
    fatima_transcript = load_legacy_transcript(
        root / "work/sample-analysis/transcript_turbo.json",
        speech_duration_sec=73.72,
        name="primary",
    )
    fatima_report = gate.evaluate(fatima_transcript, "primary")
    calls.append(
        {
            "id": "call_09",
            "duration_sec": 88.576,
            "speech_duration_sec": 73.72,
            "sample_rate_hz": 8000,
            "channels": 1,
            "level_separation_db": 38.54,
            "overlap_sec": 3.646,
            "overlap_pct": round(3.646 / 88.576 * 100, 2),
            "selected_pass": "primary",
            "baseline_quality": report_dict(fatima_report),
            "selected_quality": report_dict(fatima_report),
            "attempts": [{"name": "primary", **report_dict(fatima_report)}],
            "benchmark_source": "exploratory_baseline",
        }
    )

    # Prefer checkpointed runs from newer production-shaped pipeline versions.
    live_sources = (
        (root / "work/system-benchmark/live", "live_pipeline_v0.1"),
        (root / "work/system-benchmark/live-v2", "live_pipeline_v0.2"),
    )
    for live_dir, source_name in live_sources:
        for call in calls:
            live_path = live_dir / f"{call['id']}.json"
            if not live_path.exists():
                continue
            live = json.loads(live_path.read_text(encoding="utf-8"))
            live_attempts = [
                normalize_live_attempt(attempt) for attempt in live.get("attempts", [])
            ]
            if not live_attempts:
                continue
            overlap_ratio = call["overlap_sec"] / max(
                call["speech_duration_sec"], 1e-6
            )
            for attempt in live_attempts:
                apply_overlap_gate(attempt, overlap_ratio)
            selected_attempt = max(live_attempts, key=live_attempt_rank)
            call["selected_pass"] = selected_attempt["name"]
            call["selected_quality"] = {
                key: value for key, value in selected_attempt.items() if key != "name"
            }
            call["attempts"] = live_attempts
            call["benchmark_source"] = source_name
            selected_words = [
                Word(**word)
                for segment in live.get("transcript", {}).get("segments", [])
                for word in segment.get("words", [])
            ]
            call["uncertainty_regions"] = confidence_regions(
                selected_words,
                audio_duration_sec=float(call["duration_sec"]),
            )
            call["live_elapsed_sec"] = round(
                sum(float(attempt.get("elapsed_sec", 0.0)) for attempt in live["attempts"]),
                3,
            )

    total_duration = sum(call["duration_sec"] for call in calls)
    primary_retry_required = sum(
        call["attempts"][0]["decision"] == "retry_required" for call in calls
    )
    auto_recovered = sum(
        call["selected_pass"] == "retry"
        and call["selected_quality"]["decision"] != "retry_required"
        for call in calls
    )
    review_required = sum(
        call["selected_quality"]["decision"] == "review_required" for call in calls
    )
    unresolved_retry = sum(
        call["selected_quality"]["decision"] == "retry_required" for call in calls
    )
    accepted = sum(call["selected_quality"]["decision"] == "accepted" for call in calls)
    hallucination_regressions_cleared = sum(
        any(code in HARD_FAILURE_CODES for code in call["baseline_quality"]["critical"])
        and not any(
            code in HARD_FAILURE_CODES for code in call["selected_quality"]["critical"]
        )
        for call in calls
    )
    current_pipeline_calls = sum(
        call["benchmark_source"].startswith("live_pipeline") for call in calls
    )
    review_regions = [
        region
        for call in calls
        if call["selected_quality"]["decision"] == "review_required"
        for region in call.get("uncertainty_regions", [])
    ]
    result = {
        "schema_version": 3,
        "privacy": "Anonymized metrics only; no transcript text or caller identifiers.",
        "summary": {
            "call_count": len(calls),
            "duration_sec": round(total_duration, 3),
            "mono_8khz_count": sum(
                call["channels"] == 1 and call["sample_rate_hz"] == 8000
                for call in calls
            ),
            "primary_retry_required": primary_retry_required,
            "auto_recovered_with_retry": auto_recovered,
            "hallucination_regressions_cleared": hallucination_regressions_cleared,
            "current_pipeline_calls": current_pipeline_calls,
            "selected_accepted": accepted,
            "selected_review_required": review_required,
            "selected_retry_unresolved": unresolved_retry,
            "total_overlap_sec": round(sum(call["overlap_sec"] for call in calls), 3),
            "review_region_count": len(review_regions),
            "review_region_duration_sec": round(
                sum(float(region["duration_sec"]) for region in review_regions), 3
            ),
        },
        "calls": calls,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.public_output:
        public_output = Path(args.public_output)
        public_output.parent.mkdir(parents=True, exist_ok=True)
        public_output.write_text(
            json.dumps(public_safe_result(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
