from __future__ import annotations

"""Build a source-verified text candidate with one provider anchoring numbers."""

import argparse
import json
from pathlib import Path

from azcall.rover import anchor_numeric_tokens
from azcall.transcript_adjudicator import result_text


def _read_result(path: Path, source_id: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("source_id") != source_id:
        raise ValueError(f"Prediction source_id mismatch: {path}")
    if not result_text(payload).strip():
        raise ValueError(f"Prediction transcript is empty: {path}")
    return payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--numeric-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument(
        "--model", default="production-plus-soniox-numeric-anchor-guarded-v2"
    )
    args = parser.parse_args()

    packet = args.packet.resolve()
    anchor_dir = args.anchor_dir.resolve()
    numeric_dir = args.numeric_dir.resolve()
    output_dir = args.output_dir.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    rows = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        anchor = _read_result(anchor_dir / f"{call_id}.json", source_id)
        numeric = _read_result(numeric_dir / f"{call_id}.json", source_id)
        tokens = anchor_numeric_tokens(
            result_text(anchor),
            result_text(numeric),
            require_non_decreasing_numeric_coverage=True,
        )
        text = " ".join(token.text for token in tokens)
        row = {
            "schema_version": 1,
            "benchmark_type": "numeric_anchor_text_candidate",
            "call_id": call_id,
            "source_id": source_id,
            "provider": "local_postprocessor",
            "model": args.model,
            "anchor_model": str(
                anchor.get("model") or anchor.get("transcript", {}).get("model") or ""
            ),
            "numeric_source_model": str(
                numeric.get("model")
                or numeric.get("transcript", {}).get("model")
                or ""
            ),
            "text": text,
            "word_count": len(text.split()),
            "transcript": {"language": "aze", "text": text, "segments": []},
            "evaluation_capabilities": {
                "text": True,
                "segment_roles": False,
                "time_alignment": False,
                "diarization": False,
            },
            "accuracy_status": "awaiting_owner_gold_evaluation",
            "production_eligible": False,
        }
        _write_json(output_dir / f"{call_id}.json", row)
        rows.append(row)

    summary = {
        "schema_version": 1,
        "strategy": "non_decreasing_coverage_numeric_anchor_v2",
        "model": args.model,
        "clip_count": len(rows),
        "source_verified": True,
        "production_eligible": False,
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
