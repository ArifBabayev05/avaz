from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def _matching_audio(audio_dir: Path, stem: str) -> Path:
    matches = [audio_dir / f"{stem}{suffix}" for suffix in AUDIO_SUFFIXES]
    existing = [path for path in matches if path.is_file()]
    if len(existing) != 1:
        raise ValueError(
            f"Expected exactly one audio file for {stem}; found {len(existing)}"
        )
    return existing[0].resolve()


def stage_prediction_set(
    prediction_dir: Path,
    audio_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict:
    prediction_dir = prediction_dir.resolve()
    audio_dir = audio_dir.resolve()
    output_dir = output_dir.resolve()
    if not prediction_dir.is_dir() or not audio_dir.is_dir():
        raise ValueError("Prediction and audio directories must exist")
    if output_dir.exists():
        if not overwrite:
            raise ValueError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    rows: list[dict] = []
    source_ids: set[str] = set()
    for path in sorted(prediction_dir.glob("*.json")):
        audio_candidates = [
            audio_dir / f"{path.stem}{suffix}" for suffix in AUDIO_SUFFIXES
        ]
        if not any(candidate.is_file() for candidate in audio_candidates):
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        source_id = str(result.get("source_id", ""))
        if not source_id:
            raise ValueError(f"Prediction has no source_id: {path}")
        if source_id in source_ids:
            raise ValueError(f"Duplicate source_id: {source_id}")
        source_ids.add(source_id)
        audio_path = _matching_audio(audio_dir, path.stem)
        result.setdefault("audio", {})["path"] = str(audio_path)
        call_id = f"call_{len(rows) + 1:02d}"
        destination = output_dir / f"{call_id}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, destination)
        rows.append(
            {
                "call_id": call_id,
                "original_name": path.stem,
                "source_id": source_id,
                "audio_file": str(audio_path),
            }
        )
    if not rows:
        raise ValueError("No prediction/audio pairs were found")

    manifest = {
        "schema_version": 1,
        "prediction_count": len(rows),
        "prediction_source": str(prediction_dir),
        "audio_source": str(audio_dir),
        "calls": rows,
    }
    manifest_path = output_dir / "staging-manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage local audio paths for a private annotation packet"
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = stage_prediction_set(
        args.predictions,
        args.audio_dir,
        args.output,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {"output": str(args.output.resolve()), "calls": manifest["prediction_count"]}
        )
    )


if __name__ == "__main__":
    main()
