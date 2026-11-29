from __future__ import annotations

import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from typing import Mapping

from .quality import normalized_words, repetition_metrics
from .stt_benchmark import prediction_tokens


def load_prediction_directory(path: str | Path) -> dict[str, dict]:
    root = Path(path)
    rows: dict[str, dict] = {}
    for result_path in sorted(root.glob("call_*.json")):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        call_id = str(payload.get("call_id") or result_path.stem)
        if call_id in rows:
            raise ValueError(f"Duplicate candidate call: {call_id}")
        rows[call_id] = payload
    if not rows:
        raise ValueError(f"Candidate directory has no call results: {root}")
    return rows


def _digit_tokens(tokens: list[str]) -> list[str]:
    return [token for token in tokens if any(character.isdigit() for character in token)]


def _round_median(values: list[float]) -> float:
    return round(float(median(values)), 4) if values else 0.0


def _difficulty_proxy_tier(mean_peer_agreement: float) -> str:
    if mean_peer_agreement >= 0.8:
        return "clear_high_agreement"
    if mean_peer_agreement >= 0.6:
        return "medium_agreement"
    return "difficult_low_agreement"


def audit_candidate_sets(
    candidates: Mapping[str, Mapping[str, dict]],
    *,
    min_coverage: float = 0.55,
    max_coverage: float = 1.65,
    max_repeat_ratio: float = 0.2,
) -> dict:
    if len(candidates) < 2:
        raise ValueError("At least two candidate sets are required")
    names = sorted(candidates)
    expected_calls = set(candidates[names[0]])
    if not expected_calls:
        raise ValueError("Candidate sets cannot be empty")
    for name in names[1:]:
        if set(candidates[name]) != expected_calls:
            raise ValueError("Candidate call sets must match exactly")

    all_tokens = {
        name: {
            call_id: prediction_tokens(candidates[name][call_id])
            for call_id in sorted(expected_calls)
        }
        for name in names
    }
    signatures: dict[tuple[tuple[str, ...], ...], list[str]] = {}
    for name in names:
        signature = tuple(
            tuple(all_tokens[name][call_id]) for call_id in sorted(expected_calls)
        )
        signatures.setdefault(signature, []).append(name)
    duplicate_groups = [group for group in signatures.values() if len(group) > 1]
    duplicate_of = {
        duplicate: group[0]
        for group in duplicate_groups
        for duplicate in group[1:]
    }
    unique_names = [name for name in names if name not in duplicate_of]

    calls: list[dict] = []
    primary_counts: Counter[str] = Counter()
    for call_id in sorted(expected_calls):
        results = {name: candidates[name][call_id] for name in names}
        source_ids = {str(result.get("source_id", "")) for result in results.values()}
        if len(source_ids) != 1 or not next(iter(source_ids)):
            raise ValueError(f"Candidate sources do not match for {call_id}")
        tokens = {name: all_tokens[name][call_id] for name in names}
        typical_word_count = float(
            median(len(tokens[name]) for name in unique_names)
        )
        model_rows: list[dict] = []
        for name in names:
            current = tokens[name]
            peer_agreements = [
                SequenceMatcher(None, current, tokens[peer], autojunk=False).ratio()
                for peer in unique_names
                if peer != name and peer != duplicate_of.get(name)
            ]
            coverage = len(current) / max(typical_word_count, 1.0)
            repeat = repetition_metrics(current)
            findings: list[str] = []
            if not current:
                findings.append("EMPTY_TRANSCRIPT")
            if coverage < min_coverage:
                findings.append("TRANSCRIPT_UNDERRUN")
            if coverage > max_coverage:
                findings.append("TRANSCRIPT_OVERRUN")
            if float(repeat["duplicate_ratio"]) > max_repeat_ratio:
                findings.append("REPETITION_RISK")
            model_rows.append(
                {
                    "model": name,
                    "word_count": len(current),
                    "coverage_vs_median": round(coverage, 4),
                    "median_peer_agreement": _round_median(peer_agreements),
                    "fourgram_repeat_ratio": round(
                        float(repeat["duplicate_ratio"]), 4
                    ),
                    "digit_token_count": len(_digit_tokens(current)),
                    "findings": findings,
                    "eligible": not findings,
                    "duplicate_of": duplicate_of.get(name),
                }
            )
        eligible = [
            row
            for row in model_rows
            if row["eligible"] and row["duplicate_of"] is None
        ]
        eligible.sort(
            key=lambda row: (
                -row["median_peer_agreement"],
                abs(1.0 - row["coverage_vs_median"]),
                row["model"],
            )
        )
        proxy_primary = eligible[0]["model"] if len(eligible) >= 2 else None
        if proxy_primary:
            primary_counts[proxy_primary] += 1
        eligible_agreements = [
            float(row["median_peer_agreement"]) for row in eligible
        ]
        mean_peer_agreement = (
            sum(eligible_agreements) / len(eligible_agreements)
            if eligible_agreements
            else 0.0
        )
        digit_sequences = {
            tuple(_digit_tokens(tokens[name])) for name in unique_names
        }
        calls.append(
            {
                "call_id": call_id,
                "typical_word_count": typical_word_count,
                "proxy_primary": proxy_primary,
                "digit_sequences_exact": len(digit_sequences) == 1,
                "mean_eligible_peer_agreement": round(mean_peer_agreement, 4),
                "difficulty_proxy_tier": _difficulty_proxy_tier(
                    mean_peer_agreement
                ),
                "models": model_rows,
            }
        )

    model_summary: dict[str, dict] = {}
    for name in names:
        rows = [
            next(model for model in call["models"] if model["model"] == name)
            for call in calls
        ]
        findings = Counter(
            finding for row in rows for finding in row.get("findings", [])
        )
        model_summary[name] = {
            "clip_count": len(rows),
            "word_count": sum(int(row["word_count"]) for row in rows),
            "eligible_clip_count": sum(bool(row["eligible"]) for row in rows),
            "proxy_primary_count": primary_counts[name],
            "median_coverage_vs_median": _round_median(
                [float(row["coverage_vs_median"]) for row in rows]
            ),
            "median_peer_agreement": _round_median(
                [float(row["median_peer_agreement"]) for row in rows]
            ),
            "finding_counts": dict(sorted(findings.items())),
            "duplicate_of": duplicate_of.get(name),
        }

    pairwise: dict[str, float] = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            agreements = [
                SequenceMatcher(
                    None,
                    prediction_tokens(candidates[left][call_id]),
                    prediction_tokens(candidates[right][call_id]),
                    autojunk=False,
                ).ratio()
                for call_id in sorted(expected_calls)
            ]
            pairwise[f"{left}__{right}"] = round(sum(agreements) / len(agreements), 4)

    difficulty_counts = Counter(
        str(call["difficulty_proxy_tier"]) for call in calls
    )

    return {
        "schema_version": 1,
        "report_type": "multi_stt_candidate_health_proxy_audit",
        "clip_count": len(calls),
        "candidate_count": len(names),
        "unique_candidate_count": len(unique_names),
        "duplicate_candidate_groups": duplicate_groups,
        "digit_sequences_exact_clip_count": sum(
            bool(call["digit_sequences_exact"]) for call in calls
        ),
        "proxy_primary_counts": dict(sorted(primary_counts.items())),
        "difficulty_proxy_tier_counts": dict(sorted(difficulty_counts.items())),
        "models": model_summary,
        "pairwise_mean_token_agreement": pairwise,
        "calls": calls,
        "accuracy_status": "health_and_agreement_only_requires_adjudicated_gold",
        "note": (
            "Coverage, repetition, digit agreement, and peer agreement are risk "
            "signals. Difficulty tiers use mean eligible peer agreement: clear >= "
            "0.80, medium >= 0.60, difficult < 0.60. They are not acoustic clarity "
            "labels, WER, entity accuracy, or proof of correctness."
        ),
    }


def run_candidate_audit(
    candidate_directories: Mapping[str, str | Path],
    output_path: str | Path,
    *,
    call_ids: set[str] | None = None,
) -> dict:
    loaded = {
        name: load_prediction_directory(path)
        for name, path in candidate_directories.items()
    }
    if call_ids:
        for name, rows in loaded.items():
            missing = sorted(call_ids - set(rows))
            if missing:
                raise ValueError(f"Candidate {name} is missing calls: {missing}")
        loaded = {
            name: {call_id: rows[call_id] for call_id in sorted(call_ids)}
            for name, rows in loaded.items()
        }
    report = audit_candidate_sets(loaded)
    report["selected_call_ids"] = sorted(call_ids) if call_ids else None
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    return report
