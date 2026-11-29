from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from azcall.audio import AudioInspector
from azcall.openrouter_stt import load_env_value
from azcall.production_ensemble import (
    DEFAULT_CHUNKED_TEXT_MODEL,
    ProductionEnsembleConfig,
    ProductionEnsembleEnhancer,
)
from azcall.stt_benchmark import file_source_id


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_ids(packet: Path | None) -> dict[str, str]:
    if packet is None:
        return {}
    manifest = _read_json(packet / "tasks.json")
    return {
        str(call["call_id"]): str(call["source_id"])
        for call in manifest.get("calls", [])
    }


def _completed(path: Path, source_id: str, model: str) -> dict | None:
    if not path.exists():
        return None
    try:
        result = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    if (
        result.get("source_id") == source_id
        and result.get("model") == model
        and result.get("summary", {}).get("status") == "completed"
    ):
        return result
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run silence-aware chunked OpenRouter audio transcription"
    )
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--packet")
    parser.add_argument("--env-file", default="../.env")
    parser.add_argument("--model", default=DEFAULT_CHUNKED_TEXT_MODEL)
    parser.add_argument("--target-sec", type=float, default=24.0)
    parser.add_argument("--overlap-sec", type=float, default=2.5)
    parser.add_argument("--boundary-search-sec", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--calls", nargs="*")
    args = parser.parse_args()

    env_file = Path(args.env_file).resolve()
    openrouter_key = (load_env_value("OPENROUTER_API_KEY", env_file) or "").strip()
    elevenlabs_key = (load_env_value("ELEVENLABS_API_KEY", env_file) or "").strip()
    if not openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")
    config = ProductionEnsembleConfig(
        openrouter_api_key=openrouter_key,
        elevenlabs_api_key=elevenlabs_key or "unused-for-chunked-benchmark",
        chunked_text_model=args.model,
        chunk_target_sec=args.target_sec,
        chunk_overlap_sec=args.overlap_sec,
        chunk_boundary_search_sec=args.boundary_search_sec,
        chunk_workers=args.workers,
    )
    enhancer = ProductionEnsembleEnhancer(config)
    audio_root = Path(args.audio_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    source_ids = _source_ids(Path(args.packet).resolve() if args.packet else None)
    selected = set(args.calls or [])
    audio_files = sorted(audio_root.glob("call_*.wav"))
    if selected:
        audio_files = [path for path in audio_files if path.stem in selected]
    if not audio_files:
        raise RuntimeError("No matching call_*.wav files found")

    rows: list[dict] = []
    for position, audio_path in enumerate(audio_files, start=1):
        call_id = audio_path.stem
        source_id = source_ids.get(call_id) or file_source_id(audio_path)
        destination = output_root / f"{call_id}.json"
        cached = _completed(destination, source_id, args.model)
        if cached is not None:
            result = cached
            state = "cached"
        else:
            profile = AudioInspector().inspect(audio_path)
            result = enhancer._chunked_text_candidate(
                audio_path, source_id, float(profile.duration_sec)
            )
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(destination)
            state = "completed"
        summary = result.get("summary", {})
        row = {
            "call_id": call_id,
            "status": "completed",
            "cached": state == "cached",
            "word_count": summary.get("word_count", 0),
            "chunk_count": summary.get("chunk_count", 0),
            "cost": summary.get("cost"),
        }
        rows.append(row)
        print(
            f"[{position}/{len(audio_files)}] {call_id}: {state} "
            f"chunks={row['chunk_count']} words={row['word_count']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "provider": "openrouter_chunked_audio_context",
        "model": args.model,
        "call_count": len(rows),
        "total_reported_cost": round(
            sum(float(row.get("cost") or 0.0) for row in rows), 8
        ),
        "calls": rows,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
