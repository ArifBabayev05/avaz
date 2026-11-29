from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import aggregate_evaluations, evaluate_prediction


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a manifest of AzCall predictions and gold annotations"
    )
    parser.add_argument("manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--diarization-frame-sec", type=float, default=0.02)
    parser.add_argument("--diarization-collar-sec", type=float, default=0.25)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Manifest schema_version must be 1")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Manifest pairs must be a non-empty list")
    evaluations: list[dict] = []
    call_results: list[dict] = []
    seen_source_ids: set[str] = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"Manifest pair {index} must be an object")
        prediction_path = (manifest_path.parent / str(pair["prediction"])).resolve()
        gold_path = (manifest_path.parent / str(pair["gold"])).resolve()
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        result = evaluate_prediction(
            prediction,
            gold,
            diarization_frame_sec=args.diarization_frame_sec,
            diarization_collar_sec=args.diarization_collar_sec,
        )
        if gold["source_id"] in seen_source_ids:
            raise ValueError(f"Duplicate source_id in manifest pair {index}")
        seen_source_ids.add(gold["source_id"])
        evaluations.append(result)
        call_results.append({"source_id": gold["source_id"], "metrics": result})

    output = {
        "schema_version": 1,
        "aggregate": aggregate_evaluations(
            evaluations,
            require_production_eligible=not args.allow_provisional,
        ),
        "calls": call_results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
