from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.transcript_adjudicator import consensus_adjudicate_results


def _text(result: dict) -> str:
    transcript = result.get("transcript", {})
    segment_text = " ".join(
        str(segment.get("text") or "").strip()
        for segment in transcript.get("segments", [])
        if str(segment.get("text") or "").strip()
    )
    if segment_text:
        return segment_text
    direct = str(result.get("text") or "").strip()
    if direct:
        return direct
    direct = str(transcript.get("text") or "").strip()
    if direct:
        return direct
    return ""


def _candidate(value: str) -> tuple[str, str, Path]:
    parts = value.split("=", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            "candidate must use label=family=prediction-directory"
        )
    return parts[0], parts[1], Path(parts[2]).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deterministic text consensus predictions for a packet"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate", action="append", type=_candidate, required=True)
    parser.add_argument("--min-confidence", type=float, default=0.82)
    args = parser.parse_args()
    if len(args.candidate) < 2:
        raise SystemExit("At least two candidates are required")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    totals = {
        "region_count": 0,
        "applied_change_count": 0,
        "review_region_count": 0,
    }
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        results: list[dict] = []
        for label, family, directory in args.candidate:
            raw = json.loads((directory / f"{call_id}.json").read_text(encoding="utf-8"))
            text = _text(raw)
            if not text:
                raise ValueError(f"{label} has no transcript for {call_id}")
            results.append(
                {
                    "source_id": call["source_id"],
                    "provider": label,
                    "model": label,
                    "model_family": family,
                    "transcript": {"language": "aze", "text": text, "segments": []},
                }
            )
        consensus = consensus_adjudicate_results(
            results=results,
            primary_index=0,
            min_confidence=args.min_confidence,
        )
        summary = consensus["summary"]
        for key in totals:
            totals[key] += int(summary[key])
        (output / f"{call_id}.json").write_text(
            json.dumps(consensus, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary = {
        "schema_version": 1,
        "benchmark_type": "deterministic_text_consensus",
        "clip_count": len(manifest.get("calls", [])),
        "candidates": [
            {"label": label, "family": family} for label, family, _ in args.candidate
        ],
        **totals,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
