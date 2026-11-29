from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from azcall.evaluation import evaluate_prediction
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.prediction_set_validation import read_source_verified_json
from azcall.quality import AZ_WORD_PATTERN, normalize_word, normalized_words


def _bounded_distance(left: str, right: str, limit: int) -> int:
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        row_minimum = current[0]
        for right_index, right_character in enumerate(right, start=1):
            value = min(
                previous[right_index] + 1,
                current[right_index - 1] + 1,
                previous[right_index - 1] + int(left_character != right_character),
            )
            current.append(value)
            row_minimum = min(row_minimum, value)
        if row_minimum > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _vocabulary(rows: list[dict], *, excluded_group: str | None) -> tuple[Counter, dict[str, set[str]]]:
    counts = Counter()
    groups = defaultdict(set)
    for row in rows:
        if row["group"] == excluded_group:
            continue
        words = normalized_words(row["gold_text"])
        counts.update(words)
        for word in set(words):
            groups[word].add(row["group"])
    return counts, groups


def _mapping(
    prediction: dict,
    *,
    counts: Counter,
    groups: dict[str, set[str]],
    min_count: int,
    min_groups: int,
    min_length: int,
    max_distance: int,
) -> dict[str, str]:
    vocabulary = {
        word
        for word, count in counts.items()
        if count >= min_count
        and len(groups[word]) >= min_groups
        and len(word) >= min_length
        and word.isalpha()
    }
    text = " ".join(
        str(segment.get("text", ""))
        for segment in prediction.get("transcript", {}).get("segments", [])
    ) or str(prediction.get("transcript", {}).get("text", ""))
    mapping = {}
    for source in set(normalized_words(text)):
        if source in vocabulary or not source.isalpha() or len(source) < min_length:
            continue
        scored = [
            (_bounded_distance(source, target, max_distance), target)
            for target in vocabulary
            if abs(len(source) - len(target)) <= max_distance
        ]
        scored = [row for row in scored if row[0] <= max_distance]
        if not scored:
            continue
        best_distance = min(distance for distance, _target in scored)
        winners = sorted(target for distance, target in scored if distance == best_distance)
        if len(winners) == 1:
            mapping[source] = winners[0]
    return mapping


def _apply(prediction: dict, mapping: dict[str, str]) -> tuple[dict, int]:
    result = copy.deepcopy(prediction)
    replacements = 0

    def replace_text(text: str) -> str:
        nonlocal replacements

        def replace(match) -> str:
            nonlocal replacements
            raw = match.group(0)
            target = mapping.get(normalize_word(raw))
            if target is None:
                return raw
            replacements += 1
            if raw.isupper():
                return target.upper()
            if raw[:1].isupper():
                return target[:1].upper() + target[1:]
            return target

        return AZ_WORD_PATTERN.sub(replace, text)

    transcript = result.get("transcript", {})
    for segment in transcript.get("segments", []) or []:
        segment["text"] = replace_text(str(segment.get("text", "")))
        for word in segment.get("words", []) or []:
            word["text"] = replace_text(str(word.get("text", "")))
    transcript["text"] = replace_text(str(transcript.get("text", "")))
    return result, replacements


def _errors(prediction: dict, gold: dict) -> tuple[int, int]:
    metrics = evaluate_prediction(prediction, gold)["word_errors"]
    return (
        sum(int(metrics.get(key, 0)) for key in ("substitutions", "deletions", "insertions")),
        int(metrics["reference_words"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate conservative Gold vocabulary spelling repair by source group"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--include-revealed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    candidate_dir = args.candidate_dir.resolve()
    quality = audit_saved_gold(packet, annotator=args.annotator)
    readiness = (
        "ready_for_training_review_call_ids"
        if args.include_revealed
        else "ready_for_blind_evaluation_review_call_ids"
    )
    eligible = set(quality[readiness])
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    rows = []
    for task in tasks:
        call_id = str(task["call_id"])
        if call_id not in eligible:
            continue
        source_id = str(task["source_id"])
        prediction = read_source_verified_json(
            candidate_dir / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Domain lexicon candidate",
        )
        raw_gold = json.loads(
            (packet / "gold" / "drafts" / args.annotator / f"{call_id}.json").read_text(encoding="utf-8")
        )
        gold, _audit = normalize_owner_gold(
            raw_gold, allow_revealed_for_training=args.include_revealed
        )
        gold_text = " ".join(
            str(segment.get("text", ""))
            for segment in sorted(gold["segments"], key=lambda item: float(item["start"]))
        )
        rows.append(
            {
                "call_id": call_id,
                "group": str((task.get("clip_provenance") or {}).get("original_source_id") or source_id),
                "gold": gold,
                "gold_text": gold_text,
                "prediction": prediction,
            }
        )
    groups = sorted({row["group"] for row in rows})
    configurations = [
        {
            "min_count": count,
            "min_groups": group_count,
            "min_length": length,
            "max_distance": distance,
        }
        for count, group_count, length, distance in product(
            (2, 3, 4, 5), (2, 3), (5, 6, 7), (1, 2)
        )
    ]
    baseline_errors = sum(_errors(row["prediction"], row["gold"])[0] for row in rows)
    reference_words = sum(_errors(row["prediction"], row["gold"])[1] for row in rows)
    results = []
    for configuration in configurations:
        corrected_errors = 0
        replacement_count = 0
        folds = []
        for heldout in groups:
            counts, word_groups = _vocabulary(rows, excluded_group=heldout)
            fold_baseline = 0
            fold_corrected = 0
            fold_replacements = 0
            for row in rows:
                if row["group"] != heldout:
                    continue
                mapping = _mapping(
                    row["prediction"], counts=counts, groups=word_groups, **configuration
                )
                corrected, replacements = _apply(row["prediction"], mapping)
                fold_baseline += _errors(row["prediction"], row["gold"])[0]
                fold_corrected += _errors(corrected, row["gold"])[0]
                fold_replacements += replacements
            corrected_errors += fold_corrected
            replacement_count += fold_replacements
            folds.append(
                {
                    "heldout_group": heldout,
                    "baseline_errors": fold_baseline,
                    "corrected_errors": fold_corrected,
                    "improvement": fold_baseline - fold_corrected,
                    "replacements": fold_replacements,
                }
            )
        results.append(
            {
                "configuration": configuration,
                "corrected_errors": corrected_errors,
                "improvement": baseline_errors - corrected_errors,
                "replacement_count": replacement_count,
                "harmed_group_count": sum(fold["improvement"] < 0 for fold in folds),
                "improved_group_count": sum(fold["improvement"] > 0 for fold in folds),
                "folds": folds,
            }
        )
    results.sort(
        key=lambda row: (
            -row["improvement"],
            row["harmed_group_count"],
            row["replacement_count"],
            -row["configuration"]["min_count"],
            -row["configuration"]["min_groups"],
            -row["configuration"]["min_length"],
            row["configuration"]["max_distance"],
        )
    )
    report = {
        "schema_version": 1,
        "report_type": "source_group_cross_validated_domain_lexicon_spelling_repair",
        "call_count": len(rows),
        "source_group_count": len(groups),
        "reference_words": reference_words,
        "baseline_errors": baseline_errors,
        "best": results[0],
        "configurations": results,
        "promotion_allowed": False,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "best": results[0]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
