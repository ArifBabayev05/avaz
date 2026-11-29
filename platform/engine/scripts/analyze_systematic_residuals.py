from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from azcall.evaluation import gold_tokens, prediction_tokens
from azcall.rover import RoverToken, _align_to_anchor


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def _context(anchor: list[RoverToken], position: int) -> tuple[str, str, str]:
    previous = anchor[position - 1].normalized if position else "<s>"
    current = anchor[position].normalized
    following = (
        anchor[position + 1].normalized if position + 1 < len(anchor) else "</s>"
    )
    return previous, current, following


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit recurring residual substitutions without applying Gold-derived "
            "production corrections"
        )
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--minimum-source-count", type=int, default=2)
    parser.add_argument("--minimum-independent-support", type=int, default=2)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    pair_support: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    pair_supporters: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    pair_contexts: dict[tuple[str, str], Counter[tuple[str, str, str]]] = defaultdict(
        Counter
    )
    token_outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    context_outcomes: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    totals = Counter()

    for raw in tasks:
        call_id = str(raw["call_id"])
        source_id = str(
            raw.get("clip_provenance", {}).get("original_source_id")
            or raw.get("source_id")
        )
        gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        reference = gold_tokens(gold)
        anchor_result = json.loads(
            (anchor_root / f"{call_id}.json").read_text(encoding="utf-8")
        )
        anchor = _tokens(prediction_tokens(anchor_result))
        aligned_gold, gold_gaps = _align_to_anchor(anchor, _tokens(reference))

        candidate_alignments: dict[str, list[RoverToken | None]] = {}
        for name, directory in args.candidate_set:
            result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            candidate = _tokens(prediction_tokens(result))
            aligned, _gaps = _align_to_anchor(anchor, candidate)
            candidate_alignments[name] = aligned

        totals["reference_words"] += len(reference)
        totals["anchor_slots"] += len(anchor)
        totals["missing_gold_gap_words"] += sum(len(words) for words in gold_gaps.values())
        for position, current in enumerate(anchor):
            target = aligned_gold[position]
            target_key = "<delete>" if target is None else target.normalized
            current_key = current.normalized
            context = _context(anchor, position)
            token_outcomes[current_key][target_key] += 1
            context_outcomes[context][target_key] += 1
            if current_key == target_key:
                totals["correct_anchor_slots"] += 1
                continue

            totals["wrong_anchor_slots"] += 1
            if target is None:
                totals["gold_deletion_slots"] += 1
                continue
            pair = current_key, target_key
            supporters = {
                name
                for name, aligned in candidate_alignments.items()
                if aligned[position] is not None
                and aligned[position].normalized == target_key
            }
            pair_counts[pair] += 1
            pair_sources[pair].add(source_id)
            pair_support[pair][len(supporters)] += 1
            pair_contexts[pair][context] += 1
            for name in supporters:
                pair_supporters[pair][name] += 1
            if supporters:
                totals["candidate_supported_substitutions"] += 1
            if len(supporters) >= args.minimum_independent_support:
                totals["independently_supported_substitutions"] += 1

    recurrent = []
    guarded = []
    for pair, count in pair_counts.most_common():
        predicted, target = pair
        source_count = len(pair_sources[pair])
        if source_count < args.minimum_source_count:
            continue
        outcomes = token_outcomes[predicted]
        token_precision = outcomes[target] / max(1, sum(outcomes.values()))
        supported_count = sum(
            occurrences
            for support, occurrences in pair_support[pair].items()
            if support >= args.minimum_independent_support
        )
        row = {
            "predicted": predicted,
            "target": target,
            "count": count,
            "original_source_count": source_count,
            "token_target_precision": round(token_precision, 4),
            "independently_supported_count": supported_count,
            "support_distribution": dict(sorted(pair_support[pair].items())),
            "top_supporters": dict(pair_supporters[pair].most_common(8)),
            "contexts": [
                {
                    "previous": context[0],
                    "current": context[1],
                    "following": context[2],
                    "count": context_count,
                    "target_precision": round(
                        context_outcomes[context][target]
                        / max(1, sum(context_outcomes[context].values())),
                        4,
                    ),
                }
                for context, context_count in pair_contexts[pair].most_common(5)
            ],
        }
        recurrent.append(row)
        if (
            supported_count == count
            and token_precision >= 0.95
            and not re.search(r"\d", predicted + target)
        ):
            guarded.append(row)

    print(
        json.dumps(
            {
                "schema_version": 1,
                "anchor": str(anchor_root),
                "candidate_count": len(args.candidate_set),
                "minimum_source_count": args.minimum_source_count,
                "minimum_independent_support": args.minimum_independent_support,
                "totals": dict(totals),
                "recurrent_substitutions": recurrent,
                "guarded_correction_candidates": guarded,
                "note": (
                    "Diagnostic only. Gold-derived lexical corrections must pass "
                    "source-group holdout and representative holdout before production."
                ),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
