from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def _public_model_name(model: object) -> str:
    return str(model or "").split("/")[-1]


def build_public_production(result_dir: str | Path) -> dict:
    root = Path(result_dir)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    summary_calls = summary.get("calls", [])
    if len(summary_calls) != int(summary.get("call_count", -1)):
        raise ValueError("Production summary call coverage is incomplete")

    calls: list[dict] = []
    primary_counts: Counter[str] = Counter()
    total_words = 0
    known_words = 0
    unknown_words = 0
    system_words = 0
    excluded_count = 0
    applied_count = 0
    blocked_count = 0
    disagreement_count = 0
    review_count = 0
    role_review_count = 0
    alignments: list[float] = []
    provider_failure_count = 0

    for row in summary_calls:
        call_id = str(row.get("call_id", ""))
        if not call_id.startswith("call_"):
            raise ValueError(f"Invalid production call ID: {call_id}")
        result = json.loads((root / f"{call_id}.json").read_text(encoding="utf-8"))
        if result.get("source_id") != row.get("source_id"):
            raise ValueError(f"Production source mismatch: {call_id}")
        ensemble = result.get("ensemble", {})
        selection = ensemble.get("selection", {})
        adjudication = ensemble.get("adjudication", {})
        alignment = ensemble.get("alignment", {})
        role_audit = ensemble.get("role_audit", {})
        words = [
            word
            for segment in result.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
        ]
        role_counts = Counter(str(word.get("role") or "unknown") for word in words)
        word_count = len(words)
        known_count = sum(role_counts[role] for role in ("operator", "customer", "system"))
        primary = _public_model_name(selection.get("primary_model"))
        selected_models = selection.get("selected_models", [])
        excluded_models = selection.get("excluded_models", [])
        sequence_match = float(alignment.get("sequence_match_ratio") or 0.0)
        regions = int(adjudication.get("region_count", 0))
        reviews = int(adjudication.get("review_region_count", 0))

        primary_counts[primary] += 1
        total_words += word_count
        known_words += known_count
        unknown_words += role_counts["unknown"]
        system_words += role_counts["system"]
        excluded_count += len(excluded_models)
        applied_count += int(adjudication.get("applied_change_count", 0))
        blocked_count += int(adjudication.get("rejected_change_count", 0))
        disagreement_count += regions
        review_count += reviews
        role_review_count += int(role_audit.get("review_segment_count", 0))
        provider_failure_count += int(ensemble.get("provider_failure_count", 0))
        alignments.append(sequence_match)
        calls.append(
            {
                "id": call_id,
                "primary_model": primary,
                "selected_model_count": len(selected_models),
                "excluded_models": [
                    _public_model_name(model) for model in excluded_models
                ],
                "word_count": word_count,
                "applied_change_count": int(
                    adjudication.get("applied_change_count", 0)
                ),
                "review_region_count": reviews,
                "known_role_ratio": round(known_count / max(word_count, 1), 4),
                "sequence_match_ratio": round(sequence_match, 4),
                "status": "review_required",
            }
        )

    resolved = max(0, disagreement_count - review_count)
    return {
        "schema_version": 2,
        "privacy": (
            "Aggregate and pseudonymous production metrics only; no audio, "
            "transcript text, source hashes, or caller identifiers."
        ),
        "summary": {
            "call_count": len(calls),
            "completed_without_provider_failure_count": sum(
                int(row.get("provider_failure_count", 0)) == 0
                for row in summary_calls
            ),
            "provider_failure_count": provider_failure_count,
            "word_count": total_words,
            "primary_model_counts": dict(sorted(primary_counts.items())),
            "excluded_output_count": excluded_count,
            "applied_change_count": applied_count,
            "blocked_change_count": blocked_count,
            "disagreement_region_count": disagreement_count,
            "review_region_count": review_count,
            "role_review_segment_count": role_review_count,
            "resolved_disagreement_ratio": round(
                resolved / max(disagreement_count, 1), 4
            ),
            "known_role_ratio": round(known_words / max(total_words, 1), 4),
            "unknown_role_word_count": unknown_words,
            "system_word_count": system_words,
            "median_alignment_ratio": round(median(alignments), 4),
            "automatic_accept_count": 0,
            "human_gold_call_count": 0,
            "accuracy_status": "awaiting_adjudicated_human_gold",
        },
        "calls": calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a PII-free public production ensemble report"
    )
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = build_public_production(args.result_dir)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
