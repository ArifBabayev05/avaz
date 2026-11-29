from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.openrouter_stt import load_env_value
from azcall.transcript_adjudicator import (
    adjudicate_results,
    build_disagreement_regions,
    result_text,
)


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _load_results(call_id: str, candidate_sets: list[tuple[str, Path]]) -> list[dict]:
    results: list[dict] = []
    for index, (name, directory) in enumerate(candidate_sets):
        result = _read(directory / f"{call_id}.json")
        result = copy.deepcopy(result)
        if index == 0:
            result["model_family"] = "rover-consensus"
        result["candidate_label"] = name
        results.append(result)
    return results


def _disagreement_score(lattice: dict) -> tuple[float, int, int]:
    primary_count = max(1, len(lattice["primary_tokens"]))
    changed_positions: set[int] = set()
    insertion_regions = 0
    for region in lattice["regions"]:
        start = int(region["reference_start"])
        end = int(region["reference_end"])
        if end > start:
            changed_positions.update(range(start, end))
        else:
            insertion_regions += 1
    ratio = (len(changed_positions) + insertion_regions) / primary_count
    return round(ratio, 6), len(lattice["regions"]), primary_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run conservative text-only adjudication on the most-disputed packet calls"
        )
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default="../.env")
    parser.add_argument("--model", default="openai/gpt-5.4-nano")
    parser.add_argument("--top-calls", type=int, default=5)
    parser.add_argument("--calls", nargs="*")
    parser.add_argument("--min-confidence", type=float, default=0.82)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.candidate_set) < 3:
        parser.error("At least three candidate sets are required")
    if args.top_calls <= 0:
        parser.error("--top-calls must be positive")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    requested = set(args.calls or [])
    unknown = requested - {str(call["call_id"]) for call in calls}
    if unknown:
        raise ValueError(f"Unknown calls: {sorted(unknown)}")

    prepared: dict[str, tuple[list[dict], dict | None, tuple[float, int, int]]] = {}
    for call in calls:
        call_id = str(call["call_id"])
        results = _load_results(call_id, args.candidate_set)
        if not result_text(results[0]).strip():
            prepared[call_id] = (results, None, (0.0, 0, 0))
            continue
        usable_results = [
            results[0],
            *(result for result in results[1:] if result_text(result).strip()),
        ]
        if len(usable_results) < 2:
            prepared[call_id] = (
                usable_results,
                None,
                (0.0, 0, len(result_text(results[0]).split())),
            )
            continue
        lattice = build_disagreement_regions(usable_results, primary_index=0)
        prepared[call_id] = (
            usable_results,
            lattice,
            _disagreement_score(lattice),
        )

    ranked = sorted(
        prepared,
        key=lambda call_id: (
            prepared[call_id][2][0],
            prepared[call_id][2][1],
            call_id,
        ),
        reverse=True,
    )
    selected = requested or set(ranked[: args.top_calls])
    ranking = [
        {
            "call_id": call_id,
            "selected": call_id in selected,
            "disagreement_ratio": prepared[call_id][2][0],
            "region_count": prepared[call_id][2][1],
            "primary_word_count": prepared[call_id][2][2],
        }
        for call_id in ranked
    ]
    if args.dry_run:
        print(json.dumps({"selected_calls": sorted(selected), "ranking": ranking}, indent=2))
        return

    api_key = (load_env_value("OPENROUTER_API_KEY", Path(args.env_file)) or "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")

    rows: list[dict] = []
    total_cost = 0.0
    for position, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        destination = output / f"{call_id}.json"
        results, lattice, score = prepared[call_id]
        if call_id not in selected:
            result = copy.deepcopy(results[0])
            result["adjudication_screen"] = {
                "status": "not_selected",
                "selection_rule": "highest_candidate_disagreement_ratio",
                "disagreement_ratio": score[0],
            }
        elif lattice is None:
            result = copy.deepcopy(results[0])
            result["adjudication_screen"] = {
                "status": "no_usable_disagreement",
                "selection_rule": "highest_candidate_disagreement_ratio",
            }
        elif destination.exists():
            stored = _read(destination)
            if (
                stored.get("source_id") == results[0].get("source_id")
                and stored.get("model") == args.model
                and stored.get("summary", {}).get("status") == "review_required"
            ):
                result = stored
            else:
                result = adjudicate_results(
                    results=results,
                    model=args.model,
                    api_key=api_key,
                    primary_index=0,
                    min_confidence=args.min_confidence,
                    timeout_sec=args.timeout_sec,
                    max_tokens=args.max_tokens,
                )
        else:
            result = adjudicate_results(
                results=results,
                model=args.model,
                api_key=api_key,
                primary_index=0,
                min_confidence=args.min_confidence,
                timeout_sec=args.timeout_sec,
                max_tokens=args.max_tokens,
            )
        _write(destination, result)
        cost = float(result.get("summary", {}).get("cost") or 0.0)
        total_cost += cost
        rows.append(
            {
                "call_id": call_id,
                "selected": call_id in selected,
                "disagreement_ratio": score[0],
                "region_count": score[1],
                "applied_change_count": result.get("summary", {}).get(
                    "applied_change_count", 0
                ),
                "reported_cost": cost,
            }
        )
        print(
            f"[{position}/{len(calls)}] {call_id}: selected={call_id in selected} "
            f"changes={rows[-1]['applied_change_count']} cost={cost}",
            flush=True,
        )

    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "strategy": "top_candidate_disagreement_text_adjudication_v1",
            "model": args.model,
            "candidate_sets": [name for name, _directory in args.candidate_set],
            "selected_calls": sorted(selected),
            "total_reported_cost": round(total_cost, 8),
            "ranking": ranking,
            "calls": rows,
        },
    )


if __name__ == "__main__":
    main()
