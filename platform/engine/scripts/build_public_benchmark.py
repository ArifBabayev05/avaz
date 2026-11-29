from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path, PureWindowsPath

from azcall.models import (
    AudioProfile,
    DiarizationResult,
    QualityFinding,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.quality import QualityGate, refresh_quality_score
from azcall.roles import infer_roles, role_confidence, speaker_attribution_metrics


HARD_FAILURE_CODES = {
    "REPETITION_HALLUCINATION",
    "SEGMENT_REPETITION",
    "LOW_LEXICAL_ENTROPY",
    "PROMPT_LEAKAGE",
    "TRANSCRIPT_OVERRUN",
}


def _transcript_from_dict(raw: dict) -> TranscriptPass:
    return TranscriptPass(
        name=raw["name"],
        model=raw["model"],
        language=raw["language"],
        language_probability=float(raw["language_probability"]),
        audio_duration_sec=float(raw["audio_duration_sec"]),
        speech_duration_sec=float(raw["speech_duration_sec"]),
        elapsed_sec=float(raw["elapsed_sec"]),
        segments=[
            TranscriptSegment(
                start=float(segment["start"]),
                end=float(segment["end"]),
                text=segment["text"],
                avg_logprob=segment.get("avg_logprob"),
                no_speech_prob=segment.get("no_speech_prob"),
                words=[Word(**word) for word in segment.get("words", [])],
            )
            for segment in raw["segments"]
        ],
        metadata=raw.get("metadata", {}),
    )


def _diarization_from_dict(raw: dict) -> DiarizationResult:
    return DiarizationResult(
        sample_rate_hz=int(raw["sample_rate_hz"]),
        turns=[SpeakerTurn(**turn) for turn in raw["turns"]],
        speaker_durations_sec={
            int(speaker): float(duration)
            for speaker, duration in raw["speaker_durations_sec"].items()
        },
        overlap_intervals=[tuple(interval) for interval in raw["overlap_intervals"]],
        overlap_duration_sec=float(raw["overlap_duration_sec"]),
        strategy=raw.get("strategy", "model"),
    )


def _quality_dict(report, resolved_role_confidence: float) -> dict:
    return {
        "decision": report.decision,
        "score": report.score,
        "critical": [
            finding.code
            for finding in report.findings
            if finding.severity == "critical"
        ],
        "warnings": [
            finding.code
            for finding in report.findings
            if finding.severity == "warning"
        ],
        "metrics": copy.deepcopy(report.metrics),
        "role_confidence": resolved_role_confidence,
    }


def refreshed_selected_quality(result: dict) -> tuple[dict, dict[int, float]]:
    transcript = _transcript_from_dict(result["transcript"])
    diarization = _diarization_from_dict(result["diarization"])
    audio = AudioProfile(**result["audio"])
    report = QualityGate().evaluate(
        transcript,
        attempt=result["selected_pass"],
        audio_profile=audio,
        diarization=diarization,
    )
    role_mapping, role_scores = infer_roles(
        transcript,
        diarization,
        operator_name=result.get("operator_name"),
    )
    resolved_role_confidence = role_confidence(role_scores)
    attribution = speaker_attribution_metrics(transcript)
    report.metrics["speaker_attribution"] = attribution
    if attribution["ambiguous_overlap_words"]:
        report.findings.append(
            QualityFinding(
                code="AMBIGUOUS_OVERLAP_ATTRIBUTION",
                severity="warning",
                message="Mono overlap words require separate channels or human review.",
                evidence=attribution,
            )
        )
        report.decision = "review_required"
    if attribution["unassigned_words"]:
        report.findings.append(
            QualityFinding(
                code="UNASSIGNED_SPEAKER_WORDS",
                severity="warning",
                message="Words outside reliable diarization turns remain unassigned.",
                evidence=attribution,
            )
        )
        report.decision = "review_required"
    selected_attempt = next(
        (
            attempt
            for attempt in result.get("attempts", [])
            if attempt.get("name") == result.get("selected_pass")
        ),
        {},
    )
    role_source = selected_attempt.get("role_source", "unverified")
    if role_source not in {"pbx_channel", "operator_voiceprint"}:
        resolved_role_confidence = 0.0
        report.findings.append(
            QualityFinding(
                code="ROLE_IDENTITY_UNVERIFIED",
                severity="warning",
                message="Operator/customer identity lacks channel or voiceprint proof.",
                evidence={"lexical_candidate_mapping": role_mapping},
            )
        )
        report.decision = "review_required"
    if resolved_role_confidence < 0.55:
        report.findings.append(
            QualityFinding(
                code="ROLE_ATTRIBUTION_UNCERTAIN",
                severity="warning",
                message="Operator/customer role attribution needs verification.",
                evidence={"confidence": resolved_role_confidence},
            )
        )
        report.decision = "review_required"
    refresh_quality_score(report, role_confidence=resolved_role_confidence)
    return _quality_dict(report, resolved_role_confidence), role_scores


def normalize_attempt(attempt: dict) -> dict:
    return {
        "name": attempt["name"],
        "decision": attempt["decision"],
        "score": attempt["quality_score"],
        "critical": list(attempt.get("critical_codes", [])),
        "warnings": list(attempt.get("warning_codes", [])),
        "metrics": copy.deepcopy(attempt["metrics"]),
        "role_confidence": attempt.get("role_confidence"),
    }


def public_model_name(raw_model: str) -> str:
    return PureWindowsPath(raw_model).name or raw_model


def candidate_rank(candidate: dict) -> tuple:
    quality = candidate["selected_quality"]
    metrics = quality["metrics"]
    repetition = metrics.get("repetition", {})
    hard_count = sum(code in HARD_FAILURE_CODES for code in quality["critical"])
    decision_rank = {
        "retry_required": 0,
        "review_required": 1,
        "accepted": 2,
    }.get(quality["decision"], -1)
    mean_probability = metrics.get("mean_word_probability")
    return (
        -hard_count,
        -len(quality["critical"]),
        decision_rank,
        -len(quality["warnings"]),
        -int(repetition.get("max_count", 0)),
        -float(metrics.get("low_confidence_word_ratio", 1.0)),
        float(mean_probability) if mean_probability is not None else 0.0,
        -float(repetition.get("duplicate_ratio", 0.0)),
        float(quality["score"]),
    )


def candidate_from_result(result: dict, source: str) -> dict:
    selected_quality, role_scores = refreshed_selected_quality(result)
    attempts = [normalize_attempt(attempt) for attempt in result["attempts"]]
    selected_attempt = next(
        attempt for attempt in attempts if attempt["name"] == result["selected_pass"]
    )
    selected_attempt.update(copy.deepcopy(selected_quality))
    selected_attempt["role_scores"] = role_scores
    audio = result["audio"]
    diarization = result["diarization"]
    raw_model = str(result["transcript"]["model"])
    return {
        "duration_sec": round(float(audio["duration_sec"]), 3),
        "speech_duration_sec": round(
            float(result["transcript"]["speech_duration_sec"]), 3
        ),
        "sample_rate_hz": int(audio["sample_rate_hz"]),
        "channels": int(audio["channels"]),
        "level_separation_db": round(float(audio["level_separation_db"]), 2),
        "overlap_sec": round(float(diarization["overlap_duration_sec"]), 3),
        "overlap_pct": round(
            float(diarization["overlap_duration_sec"])
            / max(float(audio["duration_sec"]), 1e-6)
            * 100,
            2,
        ),
        "selected_pass": result["selected_pass"],
        "selected_model": public_model_name(raw_model),
        "selected_quality": selected_quality,
        "attempts": attempts,
        "uncertainty_regions": copy.deepcopy(
            selected_quality["metrics"].get("uncertainty_regions", [])
        ),
        "benchmark_source": source,
        "live_elapsed_sec": round(
            sum(float(attempt.get("elapsed_sec", 0.0)) for attempt in result["attempts"]),
            3,
        ),
    }


def public_safe(result: dict) -> dict:
    def rounded(value):
        if isinstance(value, float):
            return round(value, 4)
        if isinstance(value, list):
            return [rounded(item) for item in value]
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        return value

    public = rounded(copy.deepcopy(result))
    for call in public["calls"]:
        for quality in [
            call["baseline_quality"],
            call["selected_quality"],
            *call["attempts"],
        ]:
            repetition = quality.get("metrics", {}).get("repetition")
            if repetition is not None:
                repetition["top"] = [
                    {"count": item.get("count", 0)}
                    for item in repetition.get("top", [])
                ]
    return public


def build_benchmark(
    baseline: dict,
    result_dirs: list[Path],
    source: str,
    *,
    live_only: bool = False,
) -> dict:
    raw_results: dict[str, list[dict]] = {}
    for result_dir in result_dirs:
        for path in sorted(result_dir.glob("call_[0-9][0-9].json")):
            raw_results.setdefault(path.stem, []).append(
                json.loads(path.read_text(encoding="utf-8"))
            )

    calls: list[dict] = []
    for baseline_call in baseline["calls"]:
        call_id = baseline_call["id"]
        live_candidates: list[dict] = []
        for raw in raw_results.get(call_id, []):
            live = candidate_from_result(raw, source)
            live["id"] = call_id
            live["baseline_quality"] = copy.deepcopy(
                baseline_call["baseline_quality"]
            )
            live_candidates.append(live)
        if live_only and not live_candidates:
            raise ValueError(f"No live result found for {call_id}")
        candidates = (
            live_candidates
            if live_only
            else [copy.deepcopy(baseline_call), *live_candidates]
        )
        selected = max(candidates, key=candidate_rank)
        calls.append(selected)

    total_duration = sum(float(call["duration_sec"]) for call in calls)
    review_regions = [
        region
        for call in calls
        if call["selected_quality"]["decision"] == "review_required"
        for region in call.get("uncertainty_regions", [])
    ]
    summary = {
        "call_count": len(calls),
        "duration_sec": round(total_duration, 3),
        "mono_8khz_count": sum(
            call["channels"] == 1 and call["sample_rate_hz"] == 8000
            for call in calls
        ),
        "primary_retry_required": sum(
            call["attempts"][0]["decision"] == "retry_required" for call in calls
        ),
        "auto_recovered_with_retry": sum(
            call["selected_pass"] == "retry"
            and call["selected_quality"]["decision"] != "retry_required"
            for call in calls
        ),
        "hallucination_regressions_cleared": sum(
            any(
                code in HARD_FAILURE_CODES
                for code in call["baseline_quality"]["critical"]
            )
            and not any(
                code in HARD_FAILURE_CODES
                for code in call["selected_quality"]["critical"]
            )
            for call in calls
        ),
        "current_pipeline_calls": sum(
            str(call.get("benchmark_source", "")).startswith("live_pipeline")
            for call in calls
        ),
        "selected_accepted": sum(
            call["selected_quality"]["decision"] == "accepted" for call in calls
        ),
        "selected_review_required": sum(
            call["selected_quality"]["decision"] == "review_required"
            for call in calls
        ),
        "selected_retry_unresolved": sum(
            call["selected_quality"]["decision"] == "retry_required"
            for call in calls
        ),
        "total_overlap_sec": round(
            sum(float(call["overlap_sec"]) for call in calls), 3
        ),
        "review_region_count": len(review_regions),
        "review_region_duration_sec": round(
            sum(float(region["duration_sec"]) for region in review_regions), 3
        ),
    }
    return {
        "schema_version": 4,
        "privacy": "Anonymized metrics only; no transcript text or caller identifiers.",
        "summary": summary,
        "calls": calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="public/data/benchmark.json")
    parser.add_argument("--result-dir", action="append", required=True)
    parser.add_argument("--source", default="live_pipeline_v0.5_strict")
    parser.add_argument(
        "--live-only",
        action="store_true",
        help="Require and select only current result candidates for every benchmark call",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    result = build_benchmark(
        baseline,
        [Path(directory) for directory in args.result_dir],
        args.source,
        live_only=args.live_only,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(public_safe(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
