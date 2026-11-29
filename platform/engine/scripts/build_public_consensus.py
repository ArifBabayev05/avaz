from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from azcall.consensus import evaluate_consensus, evaluate_role_consensus
from azcall.roles import apply_role_mapping, infer_roles
if __package__:
    from .build_public_benchmark import (
        _diarization_from_dict,
        _transcript_from_dict,
        refreshed_selected_quality,
    )
else:
    from build_public_benchmark import (
        _diarization_from_dict,
        _transcript_from_dict,
        refreshed_selected_quality,
    )


def load_results(result_dirs: list[Path]) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for result_dir in result_dirs:
        for path in sorted(result_dir.glob("call_[0-9][0-9].json")):
            if path.stem in results:
                raise ValueError(f"Duplicate result for {path.stem}")
            results[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return results


def refresh_prediction(result: dict) -> dict:
    prediction = copy.deepcopy(result)
    quality, _ = refreshed_selected_quality(prediction)
    transcript = _transcript_from_dict(prediction["transcript"])
    diarization = _diarization_from_dict(prediction["diarization"])
    mapping, _ = infer_roles(
        transcript,
        diarization,
        operator_name=prediction.get("operator_name"),
    )
    word_mapping = mapping
    if "ROLE_IDENTITY_UNVERIFIED" in quality["warnings"]:
        word_mapping = {
            speaker: f"speaker_{speaker}"
            for speaker in sorted(diarization.speaker_durations_sec)
        }
        apply_role_mapping(transcript, word_mapping)
    prediction["quality"] = quality
    prediction["role_mapping"] = {
        str(speaker): role for speaker, role in mapping.items()
    }
    prediction["role_confidence"] = quality["role_confidence"]
    for segment in prediction["transcript"]["segments"]:
        for word in segment.get("words", []):
            speaker = word.get("speaker")
            if speaker is not None:
                word["role"] = word_mapping.get(int(speaker))
    return prediction


def has_verified_role_source(result: dict) -> bool:
    selected_pass = result.get("selected_pass")
    selected = next(
        (
            attempt
            for attempt in result.get("attempts", [])
            if attempt.get("name") == selected_pass
        ),
        {},
    )
    return selected.get("role_source") in {"pbx_channel", "operator_voiceprint"}


def build_consensus(
    benchmark: dict,
    domain_results: dict[str, dict],
    large_results: dict[str, dict],
) -> dict:
    call_ids = [str(call["id"]) for call in benchmark["calls"]]
    expected = set(call_ids)
    for label, results in (("domain", domain_results), ("large-v3", large_results)):
        missing = sorted(expected - set(results))
        extra = sorted(set(results) - expected)
        if missing or extra:
            raise ValueError(f"{label} coverage mismatch: missing={missing}, extra={extra}")

    domain = {call_id: refresh_prediction(domain_results[call_id]) for call_id in call_ids}
    large = {call_id: refresh_prediction(large_results[call_id]) for call_id in call_ids}
    text_reports = [
        evaluate_consensus(domain[call_id], large[call_id]) for call_id in call_ids
    ]
    role_reports = [
        evaluate_role_consensus(
            {"domain": domain[call_id], "large-v3": large[call_id]},
            min_agreeing_models=2,
        )
        for call_id in call_ids
    ]
    selected_calls = benchmark["calls"]
    count = len(call_ids)
    verified_role_calls = sum(
        has_verified_role_source(domain_results[call_id])
        and has_verified_role_source(large_results[call_id])
        for call_id in call_ids
    )
    mean_speaker_token_agreement = round(
        sum(float(report.metrics["role_token_agreement"]) for report in text_reports)
        / count,
        4,
    )
    summary = {
        "call_count": count,
        "adaptive_selected_accepted": sum(
            call["selected_quality"]["decision"] == "accepted"
            for call in selected_calls
        ),
        "adaptive_selected_review": sum(
            call["selected_quality"]["decision"] == "review_required"
            for call in selected_calls
        ),
        "adaptive_quality_floor": round(
            min(float(call["selected_quality"]["score"]) for call in selected_calls),
            4,
        ),
        "fallback_calls": sum(
            call["selected_pass"] == "model_fallback" for call in selected_calls
        ),
        "selected_domain_calls": sum(
            "azerbaijani" in str(call.get("selected_model", "")).lower()
            for call in selected_calls
        ),
        "selected_large_v3_calls": sum(
            str(call.get("selected_model", "")).lower() == "large-v3"
            for call in selected_calls
        ),
        "domain_provisional_accepted": sum(
            prediction["quality"]["decision"] == "accepted"
            for prediction in domain.values()
        ),
        "large_v3_provisional_accepted": sum(
            prediction["quality"]["decision"] == "accepted"
            for prediction in large.values()
        ),
        "strict_consensus_accepted": sum(
            report.decision == "accepted" for report in text_reports
        ),
        "strict_consensus_review": sum(
            report.decision == "review_required" for report in text_reports
        ),
        "mean_token_agreement": round(
            sum(float(report.metrics["token_agreement"]) for report in text_reports)
            / count,
            4,
        ),
        "mean_speaker_token_agreement": mean_speaker_token_agreement,
        "mean_role_token_agreement": (
            mean_speaker_token_agreement if verified_role_calls == count else 0.0
        ),
        "role_identity_verified_calls": verified_role_calls,
        "numeric_exact_calls": sum(
            bool(report.metrics["numeric_exact"]) for report in text_reports
        ),
        "role_consensus_accepted": sum(
            report.decision == "accepted" for report in role_reports
        ),
        "role_consensus_review": sum(
            report.decision == "review_required" for report in role_reports
        ),
        "role_consensus_unanimous": sum(
            int(report.metrics["agreeing_models"]) == 2 for report in role_reports
        ),
        "role_consensus_split": sum(
            int(report.metrics["agreeing_models"]) == 1 for report in role_reports
        ),
    }
    return {
        "schema_version": 2,
        "privacy": "Aggregate metrics only; no audio, transcript text or caller identifiers.",
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a PII-free public summary of the current two-model audit"
    )
    parser.add_argument("--benchmark", default="public/data/benchmark.json")
    parser.add_argument("--domain-result-dir", action="append", required=True)
    parser.add_argument("--large-result-dir", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    result = build_consensus(
        benchmark,
        load_results([Path(path) for path in args.domain_result_dir]),
        load_results([Path(path) for path in args.large_result_dir]),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
