from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.ensemble_stt import build_ensemble
from azcall.hybrid_stt import (
    fuse_chunked_results,
    fuse_results,
    merge_local_diarization,
)
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _text_candidate(path: Path, *, model: str) -> dict:
    result = _read_json(path)
    if result.get("status") == "failed":
        raise ValueError(f"Cached text candidate failed: {path}")
    text = result_text(result).strip() or str(result.get("text", "")).strip()
    if not text:
        raise ValueError(f"Cached text candidate is empty: {path}")
    result["origin_model"] = result.get("model")
    result["model"] = model
    result["model_family"] = model
    result.setdefault("transcript", {})["text"] = text
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic packet ensemble from cached candidates"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--text-set", action="append", type=_named_directory, required=True)
    parser.add_argument("--role-dir", required=True)
    parser.add_argument("--local-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.82)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    role_dir = Path(args.role_dir).resolve()
    local_dir = Path(args.local_dir).resolve() if args.local_dir else None
    output_dir = Path(args.output_dir).resolve()
    text_sets = list(args.text_set)
    manifest = _read_json(packet / "tasks.json")
    rows: list[dict] = []
    for index, call in enumerate(manifest.get("calls", []), start=1):
        call_id = str(call["call_id"])
        text_results = [
            _text_candidate(directory / f"{call_id}.json", model=model)
            for model, directory in text_sets
        ]
        role_result = _read_json(role_dir / f"{call_id}.json")
        role_segments = role_result.get("transcript", {}).get("segments", [])
        role_result.setdefault("transcript", {})["text"] = " ".join(
            str(segment.get("text", "")).strip()
            for segment in role_segments
            if str(segment.get("text", "")).strip()
        )
        fallback_reason = None
        if len(text_results) == 1:
            try:
                if text_results[0].get("chunking", {}).get("chunks"):
                    hybrid = fuse_chunked_results(
                        chunked_text_result=text_results[0],
                        timing_result=role_result,
                    )
                else:
                    hybrid = fuse_results(
                        text_result=text_results[0], role_result=role_result
                    )
            except ValueError:
                hybrid = copy.deepcopy(text_results[0])
            hybrid["selection"] = {
                "primary_model": text_sets[0][0],
                "selected_models": [text_sets[0][0]],
                "strategy_choice": "single_text_role_fusion",
                "strategy_reason": fallback_reason,
            }
            adjudicated = {
                "summary": {
                    "status": "single_text_role_fusion",
                    "review_region_count": 0,
                }
            }
        else:
            try:
                adjudicated, hybrid = build_ensemble(
                    text_results=text_results,
                    role_result=role_result,
                    min_confidence=args.min_confidence,
                )
            except ValueError as error:
                fallback_reason = str(error)
                try:
                    hybrid = fuse_results(
                        text_result=text_results[0], role_result=role_result
                    )
                except ValueError:
                    hybrid = copy.deepcopy(text_results[0])
                hybrid["selection"] = {
                    "primary_model": text_sets[0][0],
                    "selected_models": [text_sets[0][0]],
                    "strategy_choice": "health_gate_primary_fallback",
                    "strategy_reason": fallback_reason,
                }
                adjudicated = {
                    "summary": {
                        "status": "health_gate_primary_fallback",
                        "review_region_count": 0,
                    }
                }
        local_diarization_result = (
            _read_json(local_dir / f"{call_id}.json")
            if local_dir is not None
            else next(
                (
                    candidate
                    for candidate in text_results
                    if candidate.get("diarization", {}).get("turns")
                ),
                None,
            )
        )
        if (
            local_diarization_result is None
            and role_result.get("diarization", {}).get("turns")
        ):
            local_diarization_result = role_result
        if local_diarization_result is not None:
            hybrid = merge_local_diarization(hybrid, local_diarization_result)
        hybrid["call_id"] = call_id
        hybrid["status"] = "completed"
        _write_json(output_dir / f"{call_id}.json", hybrid)
        _write_json(output_dir / "adjudicated" / f"{call_id}.json", adjudicated)
        row = {
            "call_id": call_id,
            "primary_model": hybrid.get("selection", {}).get("primary_model"),
            "selected_models": hybrid.get("selection", {}).get("selected_models", []),
            "strategy_choice": hybrid.get("selection", {}).get("strategy_choice"),
            "review_region_count": hybrid.get("adjudication_summary", {}).get(
                "review_region_count", 0
            ),
            "exact_token_ratio": hybrid.get("alignment", {}).get(
                "exact_token_ratio", 0.0
            ),
            "fallback_reason": fallback_reason,
        }
        rows.append(row)
        print(
            f"[{index}/{len(manifest['calls'])}] {call_id}: "
            f"primary={row['primary_model']} strategy={row['strategy_choice']}",
            flush=True,
        )

    _write_json(
        output_dir / "summary.json",
        {
            "schema_version": 1,
            "call_count": len(rows),
            "text_models": [model for model, _directory in text_sets],
            "min_confidence": args.min_confidence,
            "calls": rows,
        },
    )


if __name__ == "__main__":
    main()
