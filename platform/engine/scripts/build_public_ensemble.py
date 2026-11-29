from __future__ import annotations

import argparse
import json
from pathlib import Path


def public_model_name(model: object) -> str:
    return str(model or "").split("/")[-1]


def build_public_ensemble(report: dict) -> dict:
    if report.get("report_type") != "adaptive_multi_stt_ensemble_proxy_audit":
        raise ValueError("Input is not an adaptive ensemble audit")
    raw_calls = report.get("calls")
    if not isinstance(raw_calls, list) or len(raw_calls) != int(
        report.get("call_count", -1)
    ):
        raise ValueError("Ensemble call coverage is incomplete")

    calls: list[dict] = []
    seen: set[str] = set()
    for raw in raw_calls:
        call_id = str(raw.get("call", ""))
        if not call_id.startswith("call_") or call_id in seen:
            raise ValueError(f"Invalid or duplicate ensemble call: {call_id}")
        seen.add(call_id)
        calls.append(
            {
                "id": call_id,
                "primary_model": public_model_name(raw.get("primary_model")),
                "selected_model_count": len(raw.get("selected_models", [])),
                "excluded_models": [
                    public_model_name(model)
                    for model in raw.get("excluded_models", [])
                ],
                "word_count": int(raw.get("word_count", 0)),
                "applied_change_count": int(raw.get("applied_change_count", 0)),
                "review_region_count": int(raw.get("review_region_count", 0)),
                "known_role_ratio": round(float(raw.get("known_role_ratio", 0)), 4),
                "sequence_match_ratio": round(
                    float(raw.get("sequence_match_ratio", 0)), 4
                ),
                "status": "review_required",
            }
        )

    primary_counts = {
        public_model_name(model): int(count)
        for model, count in report.get("primary_model_counts", {}).items()
    }
    excluded_counts = {
        public_model_name(model): int(count)
        for model, count in report.get("excluded_model_counts", {}).items()
    }
    return {
        "schema_version": 1,
        "privacy": (
            "Aggregate and pseudonymous call metrics only; no audio, transcript "
            "text, source hashes, or caller identifiers."
        ),
        "summary": {
            "call_count": len(calls),
            "word_count": int(report.get("word_count", 0)),
            "primary_model_counts": dict(sorted(primary_counts.items())),
            "excluded_model_counts": dict(sorted(excluded_counts.items())),
            "excluded_output_count": sum(excluded_counts.values()),
            "applied_change_count": int(report.get("applied_change_count", 0)),
            "blocked_change_count": int(report.get("rejected_change_count", 0)),
            "disagreement_region_count": int(
                report.get("disagreement_region_count", 0)
            ),
            "review_region_count": int(report.get("review_region_count", 0)),
            "resolved_disagreement_ratio": round(
                float(report.get("resolved_disagreement_ratio", 0)), 4
            ),
            "known_role_ratio": round(float(report.get("known_role_ratio", 0)), 4),
            "unknown_role_word_count": int(
                report.get("unknown_role_word_count", 0)
            ),
            "system_word_count": int(report.get("system_word_count", 0)),
            "median_alignment_ratio": round(
                float(report.get("median_sequence_match_ratio", 0)), 4
            ),
            "automatic_accept_count": 0,
            "human_gold_call_count": 0,
            "accuracy_status": "awaiting_adjudicated_human_gold",
        },
        "calls": calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a PII-free public adaptive ensemble audit"
    )
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    public = build_public_ensemble(report)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(public["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
