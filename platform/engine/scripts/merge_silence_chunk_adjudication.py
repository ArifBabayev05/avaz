from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge non-overlapping chunk adjudications into original calls"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--chunk-packet", type=Path, required=True)
    parser.add_argument("--chunk-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    packet = args.packet.resolve()
    chunk_packet = args.chunk_packet.resolve()
    chunk_predictions = args.chunk_predictions.resolve()
    output = args.output_dir.resolve()
    source_tasks = {
        str(call["call_id"]): call
        for call in json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    }
    grouped = defaultdict(list)
    for chunk in json.loads((chunk_packet / "tasks.json").read_text(encoding="utf-8"))["calls"]:
        provenance = chunk["chunk_provenance"]
        grouped[str(provenance["original_call_id"])].append(chunk)
    rows = []
    for call_id, chunks in grouped.items():
        task = source_tasks[call_id]
        segments = []
        models = set()
        for chunk in sorted(chunks, key=lambda item: float(item["chunk_provenance"]["start_sec"])):
            result = json.loads(
                (chunk_predictions / f"{chunk['call_id']}.json").read_text(encoding="utf-8")
            )
            models.add(str(result.get("model", "unknown")))
            offset = float(chunk["chunk_provenance"]["start_sec"])
            for raw_segment in result.get("transcript", {}).get("segments", []):
                segment = deepcopy(raw_segment)
                segment["start"] = round(offset + float(segment.get("start", 0.0)), 3)
                segment["end"] = round(offset + float(segment.get("end", 0.0)), 3)
                segment["words"] = []
                segments.append(segment)
        segments.sort(key=lambda item: (float(item["start"]), float(item["end"])))
        text = " ".join(
            str(segment.get("text", "")).strip()
            for segment in segments
            if str(segment.get("text", "")).strip()
        )
        result = {
            "schema_version": 1,
            "source_id": str(task["source_id"]),
            "provider": "google_gemini_chunk_adjudication",
            "model": "+".join(sorted(models)),
            "model_family": "gemini-audio-adjudicator-silence-chunked",
            "audio": {
                "path": str(packet / str(task["audio_file"])),
                "duration_sec": float(task["audio_duration_sec"]),
            },
            "transcript": {
                "language": "aze",
                "text": text,
                "segments": segments,
            },
            "chunking": {
                "strategy": "silence_bounded_nonoverlap_v1",
                "chunk_count": len(chunks),
                "gold_used": False,
            },
            "summary": {"status": "completed", "word_count": len(text.split())},
        }
        _write(output / f"{call_id}.json", result)
        rows.append({"call_id": call_id, "chunk_count": len(chunks)})
    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "method": "silence_bounded_nonoverlap_chunk_merge_v1",
            "call_count": len(rows),
            "calls": rows,
            "gold_used": False,
            "promotion_allowed": False,
        },
    )
    print(json.dumps({"output": str(output), "calls": rows}, indent=2))


if __name__ == "__main__":
    main()
