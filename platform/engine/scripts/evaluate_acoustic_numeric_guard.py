from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from azcall.evaluation import evaluate_prediction
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.production_ensemble import _acoustic_selection_gate


def _error_total(value: dict) -> int:
    return sum(
        int(value.get(key, 0))
        for key in ("substitutions", "deletions", "insertions")
    )


def _metrics(evaluation: dict) -> dict:
    return {
        "word_errors": _error_total(evaluation["word_errors"]),
        "reference_words": int(evaluation["word_errors"]["reference_words"]),
        "speaker_errors": _error_total(
            evaluation["speaker_attributed_word_errors"]
        ),
        "speaker_reference_words": int(
            evaluation["speaker_attributed_word_errors"]["reference_words"]
        ),
        "numeric_errors": _error_total(evaluation["numeric_entity_errors"]),
        "reference_numeric_entities": int(
            evaluation["numeric_entity_errors"]["reference_entities"]
        ),
    }


def _summarize(rows: list[dict], key: str) -> dict:
    totals = {
        metric: sum(int(row[key][metric]) for row in rows)
        for metric in (
            "word_errors",
            "reference_words",
            "speaker_errors",
            "speaker_reference_words",
            "numeric_errors",
            "reference_numeric_entities",
        )
    }
    totals.update(
        {
            "text_accuracy": round(
                1 - totals["word_errors"] / max(totals["reference_words"], 1),
                4,
            ),
            "speaker_attributed_accuracy": round(
                1
                - totals["speaker_errors"]
                / max(totals["speaker_reference_words"], 1),
                4,
            ),
            "numeric_entity_accuracy": round(
                1
                - totals["numeric_errors"]
                / max(totals["reference_numeric_entities"], 1),
                4,
            ),
        }
    )
    return totals


def build_guarded_predictions(
    *, packet: Path, production: Path, acoustic: Path, soniox: Path, output: Path
) -> list[str]:
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    output.mkdir(parents=True, exist_ok=True)
    call_ids: list[str] = []
    for task in tasks:
        call_id = str(task["call_id"])
        source_id = str(task["source_id"])
        candidates = {
            label: json.loads((directory / f"{call_id}.json").read_text(encoding="utf-8"))
            for label, directory in (
                ("production", production),
                ("acoustic", acoustic),
                ("soniox", soniox),
            )
        }
        if {str(value.get("source_id") or "") for value in candidates.values()} != {
            source_id
        }:
            raise ValueError(f"Candidate source_id mismatch: {call_id}")
        gate = _acoustic_selection_gate(
            production_result=candidates["production"],
            acoustic_result=candidates["acoustic"],
            soniox_result=candidates["soniox"],
        )
        selected_name = "acoustic" if gate["selected"] else "production"
        selected = copy.deepcopy(candidates[selected_name])
        selected["benchmark_type"] = "gold_free_acoustic_numeric_guard"
        selected["acoustic_selection_gate"] = {
            **gate,
            "selected_candidate": selected_name,
        }
        destination = output / f"{call_id}.json"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        call_ids.append(call_id)
    return call_ids


def evaluate(
    *,
    packet: Path,
    production: Path,
    acoustic: Path,
    soniox: Path,
    owner_reviewer: str = "owner",
) -> dict:
    quality = audit_saved_gold(packet, annotator=owner_reviewer)
    eligible = quality["ready_for_blind_evaluation_review_call_ids"]
    tasks = {
        str(row["call_id"]): row
        for row in json.loads((packet / "tasks.json").read_text(encoding="utf-8"))[
            "calls"
        ]
    }
    rows: list[dict] = []
    for call_id in eligible:
        raw_gold = json.loads(
            (
                packet
                / "gold"
                / "drafts"
                / owner_reviewer
                / f"{call_id}.json"
            ).read_text(encoding="utf-8")
        )
        gold, _ = normalize_owner_gold(raw_gold)
        candidates = {
            label: json.loads((directory / f"{call_id}.json").read_text(encoding="utf-8"))
            for label, directory in (
                ("production", production),
                ("acoustic", acoustic),
                ("soniox", soniox),
            )
        }
        source_ids = {str(value.get("source_id") or "") for value in candidates.values()}
        if source_ids != {str(gold["source_id"])}:
            raise ValueError(f"Candidate source_id mismatch: {call_id}")
        gate = _acoustic_selection_gate(
            production_result=candidates["production"],
            acoustic_result=candidates["acoustic"],
            soniox_result=candidates["soniox"],
        )
        selected = candidates["acoustic"] if gate["selected"] else candidates["production"]
        rows.append(
            {
                "call_id": call_id,
                "source_group": str(
                    tasks[call_id]["clip_provenance"]["original_source_id"]
                ),
                "selected": "acoustic" if gate["selected"] else "production",
                "gate": gate,
                "production": _metrics(
                    evaluate_prediction(candidates["production"], gold)
                ),
                "guarded": _metrics(evaluate_prediction(selected, gold)),
            }
        )

    wins = sum(row["guarded"]["word_errors"] < row["production"]["word_errors"] for row in rows)
    losses = sum(row["guarded"]["word_errors"] > row["production"]["word_errors"] for row in rows)
    group_deltas = {
        group: sum(
            row["guarded"]["word_errors"] - row["production"]["word_errors"]
            for row in rows
            if row["source_group"] == group
        )
        for group in sorted({row["source_group"] for row in rows})
    }
    guarded = _summarize(rows, "guarded")
    return {
        "schema_version": 1,
        "method": "gold_free_acoustic_numeric_change_with_duplicate_consensus_guard_v1",
        "clip_count": len(rows),
        "selected_acoustic_call_ids": [
            row["call_id"] for row in rows if row["selected"] == "acoustic"
        ],
        "comparison": {
            "production": _summarize(rows, "production"),
            "guarded": guarded,
        },
        "guarded_vs_production": {
            "clip_wins": wins,
            "clip_ties": len(rows) - wins - losses,
            "clip_losses": losses,
            "source_group_word_error_deltas": group_deltas,
            "harmed_source_group_count": sum(delta > 0 for delta in group_deltas.values()),
        },
        "target_85_met": (
            guarded["text_accuracy"] >= 0.85
            and guarded["speaker_attributed_accuracy"] >= 0.85
            and guarded["numeric_entity_accuracy"] >= 0.85
        ),
        "gold_used_at_runtime": False,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--soniox", type=Path, required=True)
    parser.add_argument("--owner-reviewer", default="owner")
    parser.add_argument("--prediction-output-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prediction_output_dir is not None:
        build_guarded_predictions(
            packet=args.packet.resolve(),
            production=args.production.resolve(),
            acoustic=args.acoustic.resolve(),
            soniox=args.soniox.resolve(),
            output=args.prediction_output_dir.resolve(),
        )
    report = evaluate(
        packet=args.packet.resolve(),
        production=args.production.resolve(),
        acoustic=args.acoustic.resolve(),
        soniox=args.soniox.resolve(),
        owner_reviewer=args.owner_reviewer,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps({key: report[key] for key in ("comparison", "guarded_vs_production", "target_85_met")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
