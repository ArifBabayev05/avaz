from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from azcall.evaluation import prediction_tokens
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor
from scripts.train_candidate_selector import (
    _apply_selected_words_to_anchor,
    _character_edit_distance,
)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _tokens(result: dict) -> list[RoverToken]:
    return [RoverToken(word, word) for word in prediction_tokens(result)]


_NEGATION_WORDS = frozenset({"deyil", "heç", "olmayıb", "xeyr", "yox"})


def _is_negation(word: str) -> bool:
    return word in _NEGATION_WORDS or word.startswith(("deyil", "olma"))


def _keep_anchor_for_agreed_edit(
    *,
    current: RoverToken,
    agreed: RoverToken | None,
    position: int,
    anchor_length: int,
    minimum_substitution_character_distance: int,
    protect_negation_deletion: bool,
    protect_terminal_substitution: bool,
) -> bool:
    if agreed is None:
        return protect_negation_deletion and _is_negation(current.normalized)
    if protect_terminal_substitution and position == anchor_length - 1:
        return True
    return (
        minimum_substitution_character_distance > 0
        and _character_edit_distance(current.normalized, agreed.normalized)
        < minimum_substitution_character_distance
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Apply only aligned token edits on which two independently selected "
            "candidate routes agree; keep anchor roles, timing and numeric tokens"
        )
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--first-dir", required=True)
    parser.add_argument("--second-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--minimum-substitution-character-distance",
        type=int,
        default=0,
        help=(
            "Keep the anchor for agreed single-token spelling variants closer "
            "than this character edit distance; 0 disables the guard"
        ),
    )
    parser.add_argument(
        "--protect-negation-deletion",
        action="store_true",
        help="Never delete an aligned Azerbaijani negation anchor token",
    )
    parser.add_argument(
        "--protect-terminal-substitution",
        action="store_true",
        help="Keep the final anchor token when selectors propose a replacement",
    )
    args = parser.parse_args()
    if args.minimum_substitution_character_distance < 0:
        parser.error("--minimum-substitution-character-distance cannot be negative")

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    first_root = Path(args.first_dir).resolve()
    second_root = Path(args.second_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    changed_calls = []
    unsafe_fallback_calls = []

    for task in tasks:
        call_id = str(task["call_id"])
        source_id = str(task["source_id"])
        anchor_result = read_source_verified_json(
            anchor_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Agreement anchor",
        )
        first_result = read_source_verified_json(
            first_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="First agreement candidate",
        )
        second_result = read_source_verified_json(
            second_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Second agreement candidate",
        )
        anchor = _tokens(anchor_result)
        first_aligned, _first_gaps = _align_to_anchor(anchor, _tokens(first_result))
        second_aligned, _second_gaps = _align_to_anchor(anchor, _tokens(second_result))
        selected: list[str] = []
        for position, current in enumerate(anchor):
            first = first_aligned[position]
            second = second_aligned[position]
            first_key = None if first is None else first.normalized
            second_key = None if second is None else second.normalized
            if (
                first_key == second_key
                and first_key != current.normalized
                and not any(character.isdigit() for character in current.text)
            ):
                if _keep_anchor_for_agreed_edit(
                    current=current,
                    agreed=first,
                    position=position,
                    anchor_length=len(anchor),
                    minimum_substitution_character_distance=(
                        args.minimum_substitution_character_distance
                    ),
                    protect_negation_deletion=args.protect_negation_deletion,
                    protect_terminal_substitution=args.protect_terminal_substitution,
                ):
                    selected.append(current.text)
                elif first is not None:
                    selected.append(first.text)
            else:
                selected.append(current.text)

        rendered, applied = _apply_selected_words_to_anchor(anchor_result, selected)
        unsafe_fallback = not applied and selected != prediction_tokens(anchor_result)
        rendered["agreement_guard"] = {
            "strategy": "two-selector-aligned-token-intersection-v1",
            "first_directory": str(first_root),
            "second_directory": str(second_root),
            "lexical_edit_applied": applied,
            "unsafe_edit_fallback": unsafe_fallback,
            "minimum_substitution_character_distance": (
                args.minimum_substitution_character_distance
            ),
            "protect_negation_deletion": args.protect_negation_deletion,
            "protect_terminal_substitution": args.protect_terminal_substitution,
            "gold_used": False,
        }
        _write_json_atomic(output_root / f"{call_id}.json", rendered)
        if applied:
            changed_calls.append(call_id)
        if unsafe_fallback:
            unsafe_fallback_calls.append(call_id)

    summary = {
        "schema_version": 1,
        "report_type": "two_selector_agreement_guard",
        "call_count": len(tasks),
        "changed_call_count": len(changed_calls),
        "changed_calls": changed_calls,
        "unsafe_fallback_call_count": len(unsafe_fallback_calls),
        "unsafe_fallback_calls": unsafe_fallback_calls,
        "gold_used": False,
    }
    _write_json_atomic(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
