from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from azcall.evaluation import edit_counts, gold_tokens, prediction_tokens
from azcall.prediction_set_validation import read_source_verified_json


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _alignment(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str]]:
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

    aligned = [("", "")] * len(reference)
    row, column = len(reference), len(hypothesis)
    while row or column:
        move = moves[row][column]
        if move in {"equal", "replace"}:
            aligned[row - 1] = (reference[row - 1], hypothesis[column - 1])
            row -= 1
            column -= 1
        elif move == "delete":
            aligned[row - 1] = (reference[row - 1], "")
            row -= 1
        elif move == "insert":
            column -= 1
        else:
            raise RuntimeError("Alignment backtrace failed")
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure optimistic reference-word coverage across STT candidates"
    )
    parser.add_argument("packet")
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--top-confusions", type=int, default=30)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    totals = Counter()
    candidate_correct = Counter()
    candidate_edits: dict[str, Counter] = defaultdict(Counter)
    confusion_calls: dict[tuple[str, str], set[str]] = defaultdict(set)
    confusion_models: dict[tuple[str, str], set[str]] = defaultdict(set)
    confusion_count = Counter()
    call_rows = []

    for call in tasks.get("calls", []):
        call_id = str(call["call_id"])
        source_id = str(call.get("source_id") or "")
        original_source = str(
            call.get("clip_provenance", {}).get("original_source_id")
            or source_id
        )
        gold = read_source_verified_json(
            gold_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Gold",
        )
        reference = gold_tokens(gold)
        covered = [False] * len(reference)
        per_candidate = {}
        for name, directory in args.candidate_set:
            prediction = read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Candidate {name}",
            )
            hypothesis = prediction_tokens(prediction)
            edits = edit_counts(reference, hypothesis)
            candidate_edits[name]["substitutions"] += edits.substitutions
            candidate_edits[name]["deletions"] += edits.deletions
            candidate_edits[name]["insertions"] += edits.insertions
            alignment = _alignment(reference, hypothesis)
            exact = 0
            for index, (gold_word, predicted_word) in enumerate(alignment):
                if gold_word == predicted_word:
                    covered[index] = True
                    exact += 1
                    continue
                if predicted_word:
                    key = (predicted_word, gold_word)
                    confusion_count[key] += 1
                    confusion_calls[key].add(original_source)
                    confusion_models[key].add(name)
            candidate_correct[name] += exact
            per_candidate[name] = exact
        covered_count = sum(covered)
        totals["words"] += len(reference)
        totals["covered"] += covered_count
        call_rows.append(
            {
                "call_id": call_id,
                "reference_words": len(reference),
                "covered_words": covered_count,
                "coverage": round(covered_count / max(1, len(reference)), 4),
                "candidate_correct_words": per_candidate,
            }
        )

    confusions = [
        {
            "predicted": predicted,
            "gold": gold,
            "count": count,
            "original_source_count": len(confusion_calls[(predicted, gold)]),
            "candidate_count": len(confusion_models[(predicted, gold)]),
        }
        for (predicted, gold), count in confusion_count.most_common()
        if len(confusion_calls[(predicted, gold)]) >= 2
    ][: args.top_confusions]
    report = {
        "reference_words": totals["words"],
        "optimistic_covered_words": totals["covered"],
        "optimistic_word_coverage": round(
            totals["covered"] / max(1, totals["words"]), 4
        ),
        "candidate_exact_reference_word_coverage": {
            name: round(candidate_correct[name] / max(1, totals["words"]), 4)
            for name, _directory in args.candidate_set
        },
        "candidate_edit_metrics": {
            name: {
                "substitutions": candidate_edits[name]["substitutions"],
                "deletions": candidate_edits[name]["deletions"],
                "insertions": candidate_edits[name]["insertions"],
                "errors": sum(candidate_edits[name].values()),
                "micro_word_accuracy": round(
                    1 - sum(candidate_edits[name].values()) / max(1, totals["words"]),
                    4,
                ),
            }
            for name, _directory in args.candidate_set
        },
        "note": (
            "Optimistic coverage ignores insertions and cannot be used as an accuracy "
            "score; it only tests whether at least one candidate contains each Gold word."
        ),
    }
    if not args.summary_only:
        report["calls"] = call_rows
        report["recurrent_confusions"] = confusions
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
