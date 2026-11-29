from __future__ import annotations

import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

from .hybrid_stt import add_result_to_review_packet, fuse_results
from .quality import normalized_words
from .transcript_adjudicator import consensus_adjudicate_results, result_text


TEXT_ENSEMBLE_STRATEGY_VERSION = "adaptive-family-consensus-healthy-scribe-v1"


def _repeat_ratio(tokens: list[str], size: int = 4) -> float:
    if len(tokens) < size:
        return 0.0
    ngrams = [
        tuple(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    ]
    return 1.0 - len(set(ngrams)) / len(ngrams)


def select_text_candidates(
    *,
    text_results: list[dict],
    role_result: dict,
    min_coverage: float = 0.55,
    max_coverage: float = 1.65,
    max_repeat_ratio: float = 0.2,
) -> tuple[list[dict], dict]:
    if len(text_results) < 2:
        raise ValueError("At least two text candidates are required")
    source_ids = {
        str(result.get("source_id", ""))
        for result in [*text_results, role_result]
    }
    if len(source_ids) != 1 or not next(iter(source_ids)):
        raise ValueError("Text and role candidates must refer to the same audio")

    rows = [
        {
            "result": result,
            "model": str(result.get("model") or result.get("provider") or "unknown"),
            "tokens": normalized_words(result_text(result)),
        }
        for result in text_results
    ]
    role_tokens = normalized_words(result_text(role_result))
    if any(not row["tokens"] for row in rows) or not role_tokens:
        raise ValueError("Every ensemble candidate must contain words")
    typical_word_count = float(
        median([len(row["tokens"]) for row in rows] + [len(role_tokens)])
    )

    report_rows: list[dict] = []
    for row in rows:
        peer_scores = [
            SequenceMatcher(None, row["tokens"], peer["tokens"], autojunk=False).ratio()
            for peer in rows
            if peer is not row
        ]
        role_agreement = SequenceMatcher(
            None, row["tokens"], role_tokens, autojunk=False
        ).ratio()
        peer_scores.append(role_agreement)
        word_count = len(row["tokens"])
        coverage = word_count / max(typical_word_count, 1.0)
        repeat_ratio = _repeat_ratio(row["tokens"])
        findings: list[str] = []
        if coverage < min_coverage:
            findings.append("TRANSCRIPT_UNDERRUN")
        if coverage > max_coverage:
            findings.append("TRANSCRIPT_OVERRUN")
        if repeat_ratio > max_repeat_ratio:
            findings.append("REPETITION_RISK")
        report_rows.append(
            {
                "model": row["model"],
                "word_count": word_count,
                "coverage_vs_median": round(coverage, 4),
                "median_peer_agreement": round(median(peer_scores), 4),
                "role_text_agreement": round(role_agreement, 4),
                "fourgram_repeat_ratio": round(repeat_ratio, 4),
                "findings": findings,
                "eligible": not findings,
                "_result": row["result"],
            }
        )

    eligible = [row for row in report_rows if row["eligible"]]
    if len(eligible) < 2:
        raise ValueError("Fewer than two healthy text candidates remain")
    eligible.sort(
        key=lambda row: (
            -row["median_peer_agreement"],
            -row["role_text_agreement"],
            abs(1.0 - row["coverage_vs_median"]),
            row["model"],
        )
    )
    selected_results = [row["_result"] for row in eligible]
    selected_models = [row["model"] for row in eligible]
    public_rows = [
        {key: value for key, value in row.items() if key != "_result"}
        for row in report_rows
    ]
    report = {
        "source_id": next(iter(source_ids)),
        "typical_word_count": typical_word_count,
        "primary_model": selected_models[0],
        "selected_models": selected_models,
        "excluded_models": [row["model"] for row in report_rows if not row["eligible"]],
        "models": public_rows,
        "selection_status": "proxy_only_requires_human_gold",
    }
    return selected_results, report


def build_text_review_regions(*, adjudicated: dict, hybrid: dict) -> list[dict]:
    """Map unresolved text-token regions to PII-free audio intervals."""
    adjudication = adjudicated.get("adjudication", {})
    regions = {
        str(region.get("region_id")): region
        for region in adjudication.get("regions", [])
    }
    words = [
        word
        for segment in hybrid.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
        if isinstance(word.get("text_token_index"), int)
    ]
    mapped: list[dict] = []
    for audit in adjudication.get("audit", []):
        selected_index = audit.get("selected_variant_index")
        primary_index = audit.get("primary_variant_index")
        needs_review = audit.get("status") == "unresolved" or (
            audit.get("status") == "kept_primary"
            and selected_index is not None
            and selected_index != primary_index
        )
        if not needs_review:
            continue
        region = regions.get(str(audit.get("region_id")))
        if region is None:
            continue
        reference_start = int(region.get("reference_start", 0))
        reference_end = int(region.get("reference_end", reference_start))
        anchors = [
            word
            for word in words
            if reference_start <= word["text_token_index"] < reference_end
        ]
        timing_source = "reference_tokens"
        if not anchors:
            previous = [
                word
                for word in words
                if word["text_token_index"] < reference_start
            ]
            following = [
                word
                for word in words
                if word["text_token_index"] >= reference_end
            ]
            anchors = [
                candidate
                for candidate in (
                    max(previous, key=lambda word: word["text_token_index"], default=None),
                    min(following, key=lambda word: word["text_token_index"], default=None),
                )
                if candidate is not None
            ]
            timing_source = "adjacent_tokens" if anchors else "unavailable"
        mapped.append(
            {
                "region_id": str(region.get("region_id")),
                "start": (
                    round(min(float(word["start"]) for word in anchors), 3)
                    if anchors
                    else None
                ),
                "end": (
                    round(max(float(word["end"]) for word in anchors), 3)
                    if anchors
                    else None
                ),
                "timing_source": timing_source,
                "status": str(audit.get("status")),
                "reason": str(audit.get("reason")),
                "contains_digits": bool(region.get("contains_digits", False)),
                "reference_start": reference_start,
                "reference_end": reference_end,
                "variant_count": len(region.get("variants", [])),
            }
        )
    return mapped


def _add_healthy_acoustic_text_candidate(
    *, selected: list[dict], role_result: dict, selection: dict
) -> list[dict]:
    base_models = [
        str(result.get("model") or result.get("provider") or "unknown")
        for result in selected
    ]
    base_origin_models = {
        str(result.get("origin_model") or result.get("model") or "")
        for result in selected
    }
    role_model = str(
        role_result.get("model") or role_result.get("provider") or "unknown"
    )
    role_derived_from = str(role_result.get("derived_from_model") or "")
    role_tokens = normalized_words(result_text(role_result))
    typical_word_count = float(
        median(
            len(normalized_words(result_text(result)))
            for result in selected
        )
    )
    coverage = len(role_tokens) / max(typical_word_count, 1.0)
    repeat_ratio = _repeat_ratio(role_tokens)
    reason = "included"
    included = True
    if role_model in base_models:
        included = False
        reason = "duplicate_model"
    elif role_derived_from and role_derived_from in base_origin_models:
        included = False
        reason = "derived_from_selected_model"
    elif not role_tokens:
        included = False
        reason = "empty_transcript"
    elif coverage < 0.55:
        included = False
        reason = "transcript_underrun"
    elif coverage > 1.65:
        included = False
        reason = "transcript_overrun"
    elif repeat_ratio > 0.2:
        included = False
        reason = "repetition_risk"

    selection["base_text_models"] = base_models
    selection["acoustic_text_candidate"] = {
        "model": role_model,
        "family": "elevenlabs-scribe",
        "included": included,
        "reason": reason,
        "word_count": len(role_tokens),
        "coverage_vs_base_median": round(coverage, 4),
        "fourgram_repeat_ratio": round(repeat_ratio, 4),
    }
    if not included:
        selection["selected_models"] = base_models
        return selected

    acoustic = dict(role_result)
    acoustic["model_family"] = "elevenlabs-scribe"
    candidates = [*selected, acoustic]
    selection["selected_models"] = [*base_models, role_model]
    return candidates


def _strategy_proxy(*, adjudicated: dict, hybrid: dict) -> dict:
    alignment = hybrid.get("alignment", {})
    role_counts = hybrid.get("summary", {}).get("role_word_counts", {})
    return {
        "review_region_count": int(
            adjudicated.get("summary", {}).get("review_region_count", 0)
        ),
        "sequence_match_ratio": float(
            alignment.get("sequence_match_ratio", 0.0)
        ),
        "exact_token_ratio": float(alignment.get("exact_token_ratio", 0.0)),
        "role_boundary_uncertain_word_count": int(
            alignment.get("role_boundary_uncertain_word_count", 0)
        ),
        "unknown_role_word_count": int(role_counts.get("unknown", 0)),
    }


def _prefer_acoustic_strategy(*, base: dict, augmented: dict) -> tuple[bool, str]:
    no_regression = (
        augmented["review_region_count"] <= base["review_region_count"]
        and augmented["sequence_match_ratio"] >= base["sequence_match_ratio"]
        and augmented["exact_token_ratio"] >= base["exact_token_ratio"]
        and augmented["role_boundary_uncertain_word_count"]
        <= base["role_boundary_uncertain_word_count"]
        and augmented["unknown_role_word_count"] <= base["unknown_role_word_count"]
    )
    strict_improvement = (
        augmented["review_region_count"] < base["review_region_count"]
        or augmented["sequence_match_ratio"] > base["sequence_match_ratio"]
        or augmented["exact_token_ratio"] > base["exact_token_ratio"]
        or augmented["role_boundary_uncertain_word_count"]
        < base["role_boundary_uncertain_word_count"]
        or augmented["unknown_role_word_count"] < base["unknown_role_word_count"]
    )
    if no_regression and strict_improvement:
        return True, "strict_proxy_improvement_without_role_regression"
    if not no_regression:
        return False, "proxy_or_role_regression_blocked"
    return False, "no_strict_proxy_improvement"


def build_ensemble(
    *, text_results: list[dict], role_result: dict, min_confidence: float = 0.82
) -> tuple[dict, dict]:
    selected, selection = select_text_candidates(
        text_results=text_results,
        role_result=role_result,
    )
    base_selection = {
        **selection,
        "selected_models": list(selection.get("selected_models", [])),
    }
    base_adjudicated = consensus_adjudicate_results(
        results=selected,
        primary_index=0,
        min_confidence=min_confidence,
    )
    base_adjudicated["selection"] = base_selection
    base_hybrid = fuse_results(
        text_result=base_adjudicated,
        role_result=role_result,
    )

    augmented_selection = {
        **selection,
        "selected_models": list(selection.get("selected_models", [])),
    }
    augmented_candidates = _add_healthy_acoustic_text_candidate(
        selected=selected,
        role_result=role_result,
        selection=augmented_selection,
    )
    acoustic_metadata = augmented_selection["acoustic_text_candidate"]
    selected_strategy = "base_family_consensus"
    strategy_reason = acoustic_metadata["reason"]
    adjudicated = base_adjudicated
    hybrid = base_hybrid
    chosen_selection = base_selection
    base_proxy = _strategy_proxy(adjudicated=base_adjudicated, hybrid=base_hybrid)
    augmented_proxy = None
    if acoustic_metadata["included"]:
        augmented_adjudicated = consensus_adjudicate_results(
            results=augmented_candidates,
            primary_index=0,
            min_confidence=min_confidence,
        )
        augmented_adjudicated["selection"] = augmented_selection
        augmented_hybrid = fuse_results(
            text_result=augmented_adjudicated,
            role_result=role_result,
        )
        augmented_proxy = _strategy_proxy(
            adjudicated=augmented_adjudicated,
            hybrid=augmented_hybrid,
        )
        prefer_augmented, strategy_reason = _prefer_acoustic_strategy(
            base=base_proxy,
            augmented=augmented_proxy,
        )
        if prefer_augmented:
            selected_strategy = "acoustic_augmented_family_consensus"
            adjudicated = augmented_adjudicated
            hybrid = augmented_hybrid
            chosen_selection = augmented_selection

    acoustic_metadata["selected"] = (
        selected_strategy == "acoustic_augmented_family_consensus"
    )
    chosen_selection["acoustic_text_candidate"] = acoustic_metadata
    chosen_selection["strategy_version"] = TEXT_ENSEMBLE_STRATEGY_VERSION
    chosen_selection["strategy_choice"] = selected_strategy
    chosen_selection["strategy_reason"] = strategy_reason
    strategy_comparison = {
        "selected": selected_strategy,
        "reason": strategy_reason,
        "base": base_proxy,
        "acoustic_augmented": augmented_proxy,
    }
    adjudicated["selection"] = chosen_selection
    hybrid["selection"] = chosen_selection
    hybrid["strategy_comparison"] = strategy_comparison
    hybrid["adjudication_summary"] = adjudicated["summary"]
    hybrid["adjudication_model"] = adjudicated["model"]
    hybrid["text_review_regions"] = build_text_review_regions(
        adjudicated=adjudicated,
        hybrid=hybrid,
    )
    return adjudicated, hybrid


def _write_json(path: str | Path, payload: dict) -> None:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)


def run(
    *,
    text_result_paths: list[str | Path],
    role_result_path: str | Path,
    adjudicated_output_path: str | Path,
    hybrid_output_path: str | Path,
    min_confidence: float = 0.82,
    packet_dir: str | Path | None = None,
    call_id: str | None = None,
    label: str = "Consensus / adaptive 3-STT text + Scribe roles",
) -> dict:
    text_results = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in text_result_paths
    ]
    role_result = json.loads(Path(role_result_path).read_text(encoding="utf-8"))
    adjudicated, hybrid = build_ensemble(
        text_results=text_results,
        role_result=role_result,
        min_confidence=min_confidence,
    )
    _write_json(adjudicated_output_path, adjudicated)
    _write_json(hybrid_output_path, hybrid)
    exported = None
    if packet_dir is not None or call_id is not None:
        if packet_dir is None or call_id is None:
            raise ValueError("packet_dir and call_id must be provided together")
        exported = add_result_to_review_packet(
            result_path=hybrid_output_path,
            packet_dir=packet_dir,
            call_id=call_id,
            label=label,
        )
    return {
        "selection": hybrid["selection"],
        "adjudication": adjudicated["summary"],
        "hybrid": hybrid["summary"],
        "alignment": hybrid["alignment"],
        "exported": exported,
    }


def build_corpus_report(
    *, hybrid_result_paths: list[str | Path], output_path: str | Path | None = None
) -> dict:
    if not hybrid_result_paths:
        raise ValueError("At least one hybrid result is required")
    rows: list[dict] = []
    source_ids: set[str] = set()
    for path in hybrid_result_paths:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        source_id = str(result.get("source_id", ""))
        if not source_id or source_id in source_ids:
            raise ValueError("Hybrid corpus results require unique source IDs")
        source_ids.add(source_id)
        role_counts = result.get("summary", {}).get("role_word_counts", {})
        word_count = int(result.get("summary", {}).get("word_count", 0))
        unknown_count = int(role_counts.get("unknown", 0))
        adjudication = result.get("adjudication_summary", {})
        alignment = result.get("alignment", {})
        selection = result.get("selection", {})
        rows.append(
            {
                "call": Path(path).stem,
                "source_id": source_id,
                "primary_model": selection.get("primary_model"),
                "selected_models": selection.get("selected_models", []),
                "excluded_models": selection.get("excluded_models", []),
                "word_count": word_count,
                "applied_change_count": int(
                    adjudication.get("applied_change_count", 0)
                ),
                "disagreement_region_count": int(adjudication.get("region_count", 0)),
                "unresolved_region_count": int(
                    adjudication.get("unresolved_region_count", 0)
                ),
                "rejected_change_count": int(
                    adjudication.get("rejected_change_count", 0)
                ),
                "review_region_count": int(
                    adjudication.get(
                        "review_region_count",
                        adjudication.get("unresolved_region_count", 0),
                    )
                ),
                "sequence_match_ratio": float(
                    alignment.get("sequence_match_ratio", 0.0)
                ),
                "exact_token_ratio": float(alignment.get("exact_token_ratio", 0.0)),
                "unknown_role_word_count": unknown_count,
                "known_role_ratio": round(
                    (word_count - unknown_count) / max(word_count, 1), 4
                ),
                "system_word_count": int(role_counts.get("system", 0)),
                "status": result.get("summary", {}).get("status"),
            }
        )

    total_words = sum(row["word_count"] for row in rows)
    total_unknown = sum(row["unknown_role_word_count"] for row in rows)
    total_regions = sum(row["disagreement_region_count"] for row in rows)
    total_unresolved = sum(row["unresolved_region_count"] for row in rows)
    total_review = sum(row["review_region_count"] for row in rows)
    primary_counts = Counter(str(row["primary_model"]) for row in rows)
    excluded_counts = Counter(
        str(model) for row in rows for model in row["excluded_models"]
    )
    report = {
        "schema_version": 1,
        "report_type": "adaptive_multi_stt_ensemble_proxy_audit",
        "call_count": len(rows),
        "word_count": total_words,
        "primary_model_counts": dict(sorted(primary_counts.items())),
        "excluded_model_counts": dict(sorted(excluded_counts.items())),
        "applied_change_count": sum(row["applied_change_count"] for row in rows),
        "disagreement_region_count": total_regions,
        "unresolved_region_count": total_unresolved,
        "rejected_change_count": sum(row["rejected_change_count"] for row in rows),
        "review_region_count": total_review,
        "resolved_disagreement_ratio": round(
            (total_regions - total_review) / max(total_regions, 1), 4
        ),
        "unknown_role_word_count": total_unknown,
        "known_role_ratio": round(
            (total_words - total_unknown) / max(total_words, 1), 4
        ),
        "system_word_count": sum(row["system_word_count"] for row in rows),
        "median_sequence_match_ratio": round(
            float(median(row["sequence_match_ratio"] for row in rows)), 4
        ),
        "median_exact_token_ratio": round(
            float(median(row["exact_token_ratio"] for row in rows)), 4
        ),
        "calls": rows,
        "accuracy_status": "proxy_audit_only_requires_adjudicated_human_gold",
        "note": (
            "Agreement, alignment, and known-role coverage are operational risk "
            "signals; they are not WER, SA-WER, or proof of transcript accuracy."
        ),
    }
    if output_path is not None:
        _write_json(output_path, report)
    return report
