from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from typing import Iterable, Sequence

from .quality import AZ_WORD_PATTERN, normalize_word, normalized_words


def _alignment(
    reference: Sequence[str], hypothesis: Sequence[str]
) -> list[tuple[str | None, str | None]]:
    rows = len(reference) + 1
    columns = len(hypothesis) + 1
    costs = [[0] * columns for _ in range(rows)]
    moves = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        moves[row][0] = "delete"
    for column in range(1, columns):
        costs[0][column] = column
        moves[0][column] = "insert"
    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                costs[row][column] = costs[row - 1][column - 1]
                moves[row][column] = "equal"
                continue
            choices = (
                (costs[row - 1][column - 1] + 1, 0, "replace"),
                (costs[row - 1][column] + 1, 1, "delete"),
                (costs[row][column - 1] + 1, 2, "insert"),
            )
            cost, _priority, move = min(choices)
            costs[row][column] = cost
            moves[row][column] = move
    rendered: list[tuple[str | None, str | None]] = []
    row, column = len(reference), len(hypothesis)
    while row or column:
        move = moves[row][column]
        if move in {"equal", "replace"}:
            rendered.append((reference[row - 1], hypothesis[column - 1]))
            row -= 1
            column -= 1
        elif move == "delete":
            rendered.append((reference[row - 1], None))
            row -= 1
        elif move == "insert":
            rendered.append((None, hypothesis[column - 1]))
            column -= 1
        else:
            raise RuntimeError("Lexical alignment backtrace failed")
    return list(reversed(rendered))


def train_lexical_rules(
    examples: Iterable[tuple[str, str, str]],
    *,
    min_count: int = 2,
    min_source_groups: int = 2,
    min_precision: float = 0.75,
    min_token_length: int = 3,
) -> dict:
    """Learn conservative one-token corrections from distinct audio groups.

    Examples contain ``(source_group, reference_text, hypothesis_text)``.  Exact
    occurrences count as evidence *against* replacing a token, preventing a rare
    error from turning a commonly correct word into a global rewrite rule.
    """
    if min_count < 1 or min_source_groups < 1 or min_token_length < 1:
        raise ValueError("Lexical rule thresholds must be positive")
    if not 0.0 < min_precision <= 1.0:
        raise ValueError("min_precision must be between zero and one")
    observations: dict[str, Counter[str]] = defaultdict(Counter)
    pair_groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    example_count = 0
    source_groups: set[str] = set()
    for source_group, reference_text, hypothesis_text in examples:
        example_count += 1
        source_groups.add(source_group)
        reference = normalized_words(reference_text)
        hypothesis = normalized_words(hypothesis_text)
        for target, source in _alignment(reference, hypothesis):
            if source is None or target is None:
                continue
            if not source.isalpha() or not target.isalpha():
                continue
            observations[source][target] += 1
            pair_groups[(source, target)].add(source_group)
    rules = []
    for source, targets in observations.items():
        if len(source) < min_token_length:
            continue
        target, count = targets.most_common(1)[0]
        total = sum(targets.values())
        group_count = len(pair_groups[(source, target)])
        precision = count / total
        if (
            target == source
            or count < min_count
            or group_count < min_source_groups
            or precision < min_precision
        ):
            continue
        rules.append(
            {
                "source": source,
                "target": target,
                "support": count,
                "aligned_source_occurrences": total,
                "source_group_count": group_count,
                "training_precision": round(precision, 6),
                "alternatives": dict(targets.most_common()),
            }
        )
    rules.sort(
        key=lambda row: (
            -int(row["source_group_count"]),
            -int(row["support"]),
            str(row["source"]),
        )
    )
    return {
        "schema_version": 1,
        "method": "source_group_guarded_lexical_confusion_rules_v1",
        "example_count": example_count,
        "source_group_count": len(source_groups),
        "thresholds": {
            "min_count": min_count,
            "min_source_groups": min_source_groups,
            "min_precision": min_precision,
            "min_token_length": min_token_length,
        },
        "rule_count": len(rules),
        "rules": rules,
        "gold_used_for_training": True,
        "promotion_allowed": False,
    }


def _preserve_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def _replace_text(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    replacements = 0

    def replace(match) -> str:
        nonlocal replacements
        raw = match.group(0)
        target = mapping.get(normalize_word(raw))
        if target is None:
            return raw
        replacements += 1
        return _preserve_case(raw, target)

    return AZ_WORD_PATTERN.sub(replace, text), replacements


def apply_lexical_rules(result: dict, rule_set: dict) -> dict:
    mapping = {
        str(rule["source"]): str(rule["target"])
        for rule in rule_set.get("rules", [])
    }
    rendered = deepcopy(result)
    replacements = 0
    transcript = rendered.setdefault("transcript", {})
    for segment in transcript.get("segments", []) or []:
        segment["text"], count = _replace_text(str(segment.get("text", "")), mapping)
        replacements += count
        for word in segment.get("words", []) or []:
            word["text"], _count = _replace_text(str(word.get("text", "")), mapping)
    transcript["text"], _top_count = _replace_text(
        str(transcript.get("text", "")), mapping
    )
    rendered["benchmark_type"] = "gold_trained_lexical_confusion_correction"
    rendered["provider"] = "local_lexical_confusion_corrector"
    rendered["model"] = f"{result.get('model', 'unknown')}+lexical-correction-v1"
    rendered["lexical_confusion_correction"] = {
        "strategy": str(rule_set.get("method", "unknown")),
        "rule_count": len(mapping),
        "segment_word_replacement_count": replacements,
        "gold_used_for_rule_training": True,
        "promotion_allowed": False,
    }
    return rendered

