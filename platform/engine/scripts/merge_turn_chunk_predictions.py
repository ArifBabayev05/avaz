from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _prediction_segments(result: dict, *, duration_sec: float) -> list[dict]:
    rows = result.get("transcript", {}).get("segments", [])
    rendered: list[dict] = []
    for raw in rows if isinstance(rows, list) else []:
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        rendered.append(
            {
                "start": max(0.0, min(duration_sec, float(raw.get("start", 0.0)))),
                "end": max(0.0, min(duration_sec, float(raw.get("end", duration_sec)))),
                "text": text,
                "role": str(raw.get("role", "unknown")),
            }
        )
    if rendered:
        return rendered
    text = str(result.get("text", "")).strip()
    return (
        [{"start": 0.0, "end": duration_sec, "text": text, "role": "unknown"}]
        if text
        else []
    )


def merge_predictions(
    *, packet: Path, chunk_packet: Path, predictions: Path, output: Path
) -> dict:
    packet = packet.resolve()
    chunk_packet = chunk_packet.resolve()
    predictions = predictions.resolve()
    output = output.resolve()
    source_calls = {
        str(row["call_id"]): row
        for row in json.loads((packet / "tasks.json").read_text(encoding="utf-8"))[
            "calls"
        ]
    }
    chunks = json.loads(
        (chunk_packet / "tasks.json").read_text(encoding="utf-8")
    )["calls"]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        provenance = chunk.get("preprocessing_provenance", {})
        grouped[str(provenance["original_call_id"])].append(chunk)

    summary_rows: list[dict] = []
    for call_id, call_chunks in sorted(grouped.items()):
        source = source_calls[call_id]
        segments: list[dict] = []
        models: set[str] = set()
        for chunk in sorted(
            call_chunks,
            key=lambda row: float(row["preprocessing_provenance"]["start_sec"]),
        ):
            result_path = predictions / f"{chunk['call_id']}.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") != "completed":
                raise ValueError(f"Incomplete turn chunk prediction: {chunk['call_id']}")
            if result.get("source_id") != chunk["source_id"]:
                raise ValueError(f"Turn chunk source_id mismatch: {chunk['call_id']}")
            models.add(str(result.get("model", "unknown")))
            provenance = chunk["preprocessing_provenance"]
            offset = float(provenance["start_sec"])
            duration = float(chunk["audio_duration_sec"])
            anchor_roles = [
                str(role)
                for role in provenance.get("anchor_roles", [])
                if str(role) in {"operator", "customer", "system"}
            ]
            fixed_role = anchor_roles[0] if len(set(anchor_roles)) == 1 else None
            for raw in _prediction_segments(result, duration_sec=duration):
                role = fixed_role or str(raw.get("role", "unknown"))
                if role not in {"operator", "customer", "system", "unknown"}:
                    role = "unknown"
                segments.append(
                    {
                        "start": round(offset + float(raw["start"]), 3),
                        "end": round(offset + float(raw["end"]), 3),
                        "text": raw["text"],
                        "speaker": role,
                        "role": role,
                        "words": [],
                    }
                )
        segments.sort(key=lambda row: (float(row["start"]), float(row["end"])))
        text = " ".join(segment["text"] for segment in segments).strip()
        merged = {
            "schema_version": 1,
            "source_id": str(source["source_id"]),
            "provider": "openrouter_turn_chunk_audio",
            "model": "+".join(sorted(models)),
            "model_family": "turn-chunk-audio-only",
            "transcript": {
                "language": "aze",
                "text": text,
                "audio_duration_sec": float(source["audio_duration_sec"]),
                "segments": segments,
            },
            "diarization": {
                "turns": [
                    {
                        "start": segment["start"],
                        "end": segment["end"],
                        "speaker": segment["speaker"],
                    }
                    for segment in segments
                ],
                "overlap_intervals": [],
                "strategy": "anchor_turn_role_transfer",
            },
            "summary": {
                "status": "completed",
                "word_count": len(text.split()),
                "chunk_count": len(call_chunks),
            },
            "turn_chunking": {
                "strategy": "anchor-turn-bounded-nonoverlap-v1",
                "gold_used": False,
            },
        }
        _write(output / f"{call_id}.json", merged)
        summary_rows.append(
            {
                "call_id": call_id,
                "chunk_count": len(call_chunks),
                "word_count": len(text.split()),
            }
        )
    summary = {
        "schema_version": 1,
        "method": "anchor_turn_bounded_audio_only_merge_v1",
        "call_count": len(summary_rows),
        "calls": summary_rows,
        "gold_used": False,
        "promotion_allowed": False,
    }
    _write(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge non-overlapping turn-chunk audio transcripts"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--chunk-packet", type=Path, required=True)
    parser.add_argument("--chunk-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = merge_predictions(
        packet=args.packet,
        chunk_packet=args.chunk_packet,
        predictions=args.chunk_predictions,
        output=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
