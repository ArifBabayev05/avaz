from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .evaluation import normalized_words, validate_gold


SPARSE_SEGMENT_MIN_DURATION_SEC = 4.0
SPARSE_SEGMENT_MIN_WORDS_PER_SEC = 0.55
OVERLAP_DUPLICATE_MIN_WORDS = 2


def confirmed_quality_call_ids(
    packet_dir: Path,
    *,
    annotator: str,
    known_call_ids: set[str],
) -> set[str]:
    """Load explicit human confirmation of heuristic-only Gold warnings."""
    path = packet_dir / "gold" / "quality-confirmations" / f"{annotator}.json"
    if not path.is_file():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("annotator") != annotator:
        raise ValueError("Gold quality confirmation metadata is invalid")
    values = payload.get("confirmed_call_ids")
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("Gold quality confirmed_call_ids must be a string list")
    confirmed = set(values)
    unknown = sorted(confirmed - known_call_ids)
    if unknown:
        raise ValueError(f"Unknown confirmed Gold calls: {unknown}")
    return confirmed


def _longest_shared_phrase(left: list[str], right: list[str]) -> list[str]:
    """Return the longest shared contiguous phrase, preferring the left order."""
    for length in range(min(len(left), len(right)), OVERLAP_DUPLICATE_MIN_WORDS - 1, -1):
        right_phrases = {
            tuple(right[start : start + length])
            for start in range(len(right) - length + 1)
        }
        for start in range(len(left) - length + 1):
            phrase = tuple(left[start : start + length])
            if phrase in right_phrases:
                return list(phrase)
    return []


def audit_gold_quality(gold: dict, *, task: dict | None = None) -> dict:
    """Find annotation defects before a draft is used for training or scoring.

    This audit is deliberately diagnostic. It never rewrites human text and it
    does not compare against a model transcript.
    """
    validate_gold(gold)
    if task is not None and str(task.get("source_id") or "") != str(
        gold.get("source_id") or ""
    ):
        raise ValueError("Gold source_id does not match its packet task")

    segments = gold.get("segments", [])
    warnings: list[dict] = []
    word_count = 0
    intelligible_duration_sec = 0.0
    presegmented = bool(
        (gold.get("annotation_provenance") or {}).get(
            "presegmented_timestamps", False
        )
    )
    tokens_by_segment: list[list[str]] = []

    for index, segment in enumerate(segments):
        tokens = normalized_words(str(segment.get("text", "")))
        tokens_by_segment.append(tokens)
        word_count += len(tokens)
        duration = max(0.0, float(segment["end"]) - float(segment["start"]))
        if not segment.get("unintelligible"):
            intelligible_duration_sec += duration
        if segment.get("unintelligible") and tokens:
            warnings.append(
                {
                    "code": "TEXT_ON_UNINTELLIGIBLE_SEGMENT",
                    "severity": "review",
                    "segment_indices": [index],
                    "message": (
                        "Eşidilmir seçilən hissədə mətn də var; mətn və bayraqdan "
                        "hansının doğru olduğunu yoxlayın."
                    ),
                }
            )
        if (
            presegmented
            and not segment.get("unintelligible")
            and duration >= SPARSE_SEGMENT_MIN_DURATION_SEC
            and len(tokens) / duration < SPARSE_SEGMENT_MIN_WORDS_PER_SEC
        ):
            warnings.append(
                {
                    "code": "SPARSE_LONG_SPEECH_SEGMENT",
                    "severity": "review",
                    "segment_indices": [index],
                    "duration_sec": round(duration, 3),
                    "word_count": len(tokens),
                    "message": (
                        "Uzun danışıq hissəsində çox az söz yazılıb; bütün eşidilən "
                        "sözlərin daxil edildiyini yoxlayın."
                    ),
                }
            )

    duplicate_pairs: set[tuple[int, int]] = set()
    for left_index, left in enumerate(segments):
        for right_index in range(left_index + 1, len(segments)):
            right = segments[right_index]
            overlap_sec = min(float(left["end"]), float(right["end"])) - max(
                float(left["start"]), float(right["start"])
            )
            if overlap_sec <= 0:
                continue
            phrase = _longest_shared_phrase(
                tokens_by_segment[left_index], tokens_by_segment[right_index]
            )
            if not phrase or (left_index, right_index) in duplicate_pairs:
                continue
            duplicate_pairs.add((left_index, right_index))
            cross_role = str(left.get("role")) != str(right.get("role"))
            warnings.append(
                {
                    "code": (
                        "CROSS_ROLE_OVERLAP_DUPLICATE"
                        if cross_role
                        else "SAME_ROLE_OVERLAP_DUPLICATE"
                    ),
                    "severity": "review",
                    "segment_indices": [left_index, right_index],
                    "shared_phrase": " ".join(phrase),
                    "message": (
                        "Eyni sözlər kəsişən iki sətirə yazılıb; sözlərin yalnız "
                        "bir dəfə və onu deyən sətirdə qalmasını yoxlayın."
                    ),
                }
            )

    provenance = gold.get("annotation_provenance") or {}
    candidates_revealed = bool(provenance.get("model_candidates_revealed", False))
    issue_counts = Counter(item["code"] for item in warnings)
    return {
        "schema_version": 1,
        "source_id": str(gold.get("source_id") or ""),
        "annotator": str(gold.get("annotator") or ""),
        "review_status": str(gold.get("review_status") or ""),
        "segment_count": len(segments),
        "word_count": word_count,
        "intelligible_duration_sec": round(intelligible_duration_sec, 3),
        "word_density_per_sec": (
            round(word_count / intelligible_duration_sec, 4)
            if intelligible_duration_sec
            else None
        ),
        "model_candidates_revealed": candidates_revealed,
        "issue_count": len(warnings),
        "issue_counts": dict(sorted(issue_counts.items())),
        "warnings": warnings,
        "ready_for_training_review": not warnings,
        "ready_for_blind_evaluation_review": not warnings and not candidates_revealed,
        "note": (
            "Heuristic preflight only. A human must resolve warnings; passing this "
            "audit does not turn a single-annotator draft into production Gold."
        ),
    }


def audit_saved_gold(packet_dir: Path, *, annotator: str) -> dict:
    packet_dir = packet_dir.resolve()
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("Packet has no calls")
    tasks = {str(call["call_id"]): call for call in calls}
    confirmed = confirmed_quality_call_ids(
        packet_dir,
        annotator=annotator,
        known_call_ids=set(tasks),
    )
    gold_root = packet_dir / "gold" / "drafts" / annotator
    unknown_files = sorted(
        path.stem
        for path in gold_root.glob("call_*.json")
        if path.stem not in tasks
    )
    if unknown_files:
        raise ValueError(f"Unknown Gold calls: {unknown_files}")

    results: dict[str, dict] = {}
    for call_id, task in tasks.items():
        path = gold_root / f"{call_id}.json"
        if not path.is_file():
            continue
        gold = json.loads(path.read_text(encoding="utf-8"))
        if str(gold.get("annotator") or "") != annotator:
            raise ValueError(f"Gold annotator mismatch for {call_id}")
        result = audit_gold_quality(gold, task=task)
        result["quality_warnings_confirmed"] = call_id in confirmed
        if call_id in confirmed:
            result["ready_for_training_review"] = True
            result["ready_for_blind_evaluation_review"] = not result[
                "model_candidates_revealed"
            ]
        results[call_id] = result

    ready = sorted(
        call_id
        for call_id, result in results.items()
        if result["ready_for_training_review"]
    )
    blind_ready = sorted(
        call_id
        for call_id, result in results.items()
        if result["ready_for_blind_evaluation_review"]
    )
    needs_review = sorted(set(results) - set(ready))
    revealed = sorted(
        call_id
        for call_id, result in results.items()
        if result["model_candidates_revealed"]
    )
    issue_counts = Counter(
        code
        for result in results.values()
        for code, count in result["issue_counts"].items()
        for _ in range(count)
    )
    missing = sorted(set(tasks) - set(results))
    blockers = ["Single-annotator drafts are not independently adjudicated"]
    if missing:
        blockers.append("All packet calls are not yet saved")
    if needs_review:
        blockers.append("One or more saved calls have annotation quality warnings")
    return {
        "schema_version": 1,
        "packet": str(packet_dir),
        "annotator": annotator,
        "expected_call_count": len(tasks),
        "saved_call_count": len(results),
        "missing_call_ids": missing,
        "ready_for_training_review_call_ids": ready,
        "ready_for_blind_evaluation_review_call_ids": blind_ready,
        "needs_human_quality_review_call_ids": needs_review,
        "model_candidates_revealed_call_ids": revealed,
        "quality_warning_confirmed_call_ids": sorted(set(results) & confirmed),
        "issue_counts": dict(sorted(issue_counts.items())),
        "calls": results,
        "production_gold_ready": False,
        "production_gold_blockers": blockers,
    }
