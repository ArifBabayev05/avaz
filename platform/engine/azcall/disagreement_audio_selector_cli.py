from __future__ import annotations

import argparse
import json
from pathlib import Path

from .disagreement_audio_selector import (
    apply_decisions,
    build_disagreements,
    disagreements_digest,
    select_with_audio,
)
from .evaluation import edit_counts, gold_tokens, prediction_tokens
from .openrouter_stt import load_env_value


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _errors(reference: list[str], hypothesis: list[str]) -> int:
    counts = edit_counts(reference, hypothesis)
    return counts.substitutions + counts.deletions + counts.insertions


def _source_audio(call: dict) -> Path:
    provenance = call.get("selector_union_provenance", {})
    packet = Path(str(provenance.get("packet", "")))
    source_call_id = str(provenance.get("source_call_id", ""))
    if not packet.is_dir() or not source_call_id:
        raise ValueError(f"Missing source provenance for {call.get('call_id')}")
    path = packet / "audio" / f"{source_call_id}.wav"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run(args: argparse.Namespace) -> dict:
    tasks = _load(args.packet / "tasks.json")
    task_rows = {
        str(row["call_id"]): row for row in tasks.get("calls", []) if isinstance(row, dict)
    }
    selected_ids = args.calls or sorted(task_rows)
    unknown = sorted(set(selected_ids) - task_rows.keys())
    if unknown:
        raise ValueError(f"Unknown call ids: {', '.join(unknown)}")

    candidate_dirs = sorted(path for path in args.candidate_root.iterdir() if path.is_dir())
    if not candidate_dirs:
        raise ValueError(f"No candidate directories in {args.candidate_root}")
    timing_dir = args.candidate_root / args.timing_candidate
    if not timing_dir.is_dir():
        raise ValueError(f"Timing candidate does not exist: {timing_dir}")

    api_key = (load_env_value("GEMINI_API_KEY", args.env_file) or "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing")

    rows: list[dict] = []
    total_reference = 0
    baseline_errors = 0
    selected_errors = 0
    for index, call_id in enumerate(selected_ids, start=1):
        task = task_rows[call_id]
        anchor = _load(args.anchor_dir / f"{call_id}.json")
        candidates = [
            _load(path / f"{call_id}.json")
            for path in candidate_dirs
            if (path / f"{call_id}.json").is_file()
        ]
        timing = _load(timing_dir / f"{call_id}.json")
        disagreements = build_disagreements(
            anchor_result=anchor,
            candidate_results=candidates,
            timing_result=timing,
            minimum_alternative_support=args.minimum_alternative_support,
            maximum_options=args.maximum_options,
        )
        if disagreements:
            evidence = select_with_audio(
                audio_path=_source_audio(task),
                api_key=api_key,
                disagreements=disagreements,
                model=args.model,
                timeout_sec=args.timeout_seconds,
            )
            selected = apply_decisions(
                anchor_result=anchor,
                evidence=evidence,
                accepted_confidences=args.accepted_confidences,
            )
        else:
            evidence = {
                "schema_version": 1,
                "model": args.model,
                "disagreements_digest": disagreements_digest([]),
                "disagreements": [],
                "decisions": [],
                "elapsed_sec": 0.0,
            }
            selected = apply_decisions(
                anchor_result=anchor,
                evidence=evidence,
                accepted_confidences=args.accepted_confidences,
            )

        gold = _load(
            args.packet / "gold" / "owner-reviewed" / "union" / f"{call_id}.json"
        )
        reference = gold_tokens(gold)
        before = _errors(reference, prediction_tokens(anchor))
        after = _errors(reference, prediction_tokens(selected))
        total_reference += len(reference)
        baseline_errors += before
        selected_errors += after
        accepted_changes = int(
            selected.get("audio_disagreement_selector", {}).get("accepted_change_count", 0)
        )
        row = {
            "call_id": call_id,
            "source_id": task.get("source_id"),
            "disagreement_count": len(disagreements),
            "accepted_change_count": accepted_changes,
            "baseline_errors": before,
            "selected_errors": after,
            "improvement": before - after,
        }
        rows.append(row)
        _write(args.output / "evidence" / f"{call_id}.json", evidence)
        _write(args.output / "predictions" / f"{call_id}.json", selected)
        print(
            f"[{index:02d}/{len(selected_ids):02d}] {call_id}: "
            f"choices={len(disagreements)} changes={accepted_changes} "
            f"errors={before}->{after}",
            flush=True,
        )

    report = {
        "schema_version": 1,
        "experiment": "bounded_timed_audio_disagreement_selector",
        "gold_used_for_model_decisions": False,
        "gold_used_for_offline_evaluation": True,
        "model": args.model,
        "candidate_names": [path.name for path in candidate_dirs],
        "minimum_alternative_support": args.minimum_alternative_support,
        "maximum_options": args.maximum_options,
        "accepted_confidences": sorted(args.accepted_confidences),
        "call_count": len(rows),
        "reference_words": total_reference,
        "baseline_errors": baseline_errors,
        "selected_errors": selected_errors,
        "baseline_word_accuracy": round(1 - baseline_errors / max(1, total_reference), 4),
        "selected_word_accuracy": round(1 - selected_errors / max(1, total_reference), 4),
        "wins": sum(row["improvement"] > 0 for row in rows),
        "ties": sum(row["improvement"] == 0 for row in rows),
        "losses": sum(row["improvement"] < 0 for row in rows),
        "calls": rows,
    }
    _write(args.output / "report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a conservative audio judge on bounded candidate disagreements"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calls", nargs="*", default=[])
    parser.add_argument("--timing-candidate", default="production")
    parser.add_argument("--model", default="gemini-3.7-flash")
    parser.add_argument("--minimum-alternative-support", type=int, default=1)
    parser.add_argument("--maximum-options", type=int, default=4)
    parser.add_argument("--accepted-confidences", nargs="+", default=["high"])
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
