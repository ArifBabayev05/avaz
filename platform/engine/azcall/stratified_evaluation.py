from __future__ import annotations

from collections import Counter


def _word_errors(call: dict) -> Counter:
    row = call.get("metrics", {}).get("word_errors", {})
    required = ("substitutions", "deletions", "insertions", "reference_words")
    if any(key not in row for key in required):
        raise ValueError(f"Missing word error counts for {call.get('call_id')}")
    return Counter({key: int(row[key]) for key in required})


def _summary(counts: Counter, call_count: int) -> dict:
    errors = (
        counts["substitutions"]
        + counts["deletions"]
        + counts["insertions"]
    )
    reference_words = counts["reference_words"]
    return {
        "call_count": call_count,
        "reference_words": reference_words,
        "substitutions": counts["substitutions"],
        "deletions": counts["deletions"],
        "insertions": counts["insertions"],
        "errors": errors,
        "micro_word_accuracy": round(
            1 - errors / max(1, reference_words), 4
        ),
    }


def summarize(evaluation: dict, agreement_audit: dict) -> dict:
    evaluation_calls = {
        str(call["call_id"]): call for call in evaluation.get("calls", [])
    }
    tiers = {
        str(call["call_id"]): str(call["difficulty_proxy_tier"])
        for call in agreement_audit.get("calls", [])
    }
    if set(evaluation_calls) != set(tiers):
        missing_metrics = sorted(set(tiers) - set(evaluation_calls))
        missing_tiers = sorted(set(evaluation_calls) - set(tiers))
        raise ValueError(
            "Evaluation and agreement call sets differ: "
            f"missing_metrics={missing_metrics}, missing_tiers={missing_tiers}"
        )

    counts_by_tier: dict[str, Counter] = {}
    calls_by_tier: Counter = Counter()
    overall = Counter()
    for call_id, call in evaluation_calls.items():
        counts = _word_errors(call)
        tier = tiers[call_id]
        counts_by_tier.setdefault(tier, Counter()).update(counts)
        calls_by_tier[tier] += 1
        overall.update(counts)

    return {
        "schema_version": 1,
        "report_type": "gold_word_accuracy_by_agreement_difficulty_proxy",
        "model": evaluation.get("model"),
        "gold_standard": evaluation.get("gold_standard"),
        "overall": _summary(overall, len(evaluation_calls)),
        "strata": {
            tier: _summary(counts_by_tier[tier], calls_by_tier[tier])
            for tier in sorted(counts_by_tier)
        },
        "note": (
            "The tiers come from cross-provider transcript agreement, not from Gold "
            "or a human acoustic-clarity label. Accuracy is computed only from the "
            "human Gold evaluation report."
        ),
    }
