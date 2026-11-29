from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import wave
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() not in {1, 2} or source.getsampwidth() != 2:
            raise ValueError(f"Processed audio must be PCM16 mono/stereo WAV: {path}")
        return source.getnframes() / source.getframerate()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_preprocessed_packet(
    *,
    source_packet: Path,
    processed_audio_dir: Path,
    output_packet: Path,
    transform: str,
    selected_calls: set[str] | None = None,
) -> dict:
    source_packet = source_packet.resolve()
    processed_audio_dir = processed_audio_dir.resolve()
    output_packet = output_packet.resolve()
    manifest = _read(source_packet / "tasks.json")
    if manifest.get("schema_version") != 1 or manifest.get("private") is not True:
        raise ValueError("Source must be a private schema-v1 packet")
    raw_calls = manifest.get("calls")
    if not isinstance(raw_calls, list) or not raw_calls:
        raise ValueError("Source packet has no calls")

    known = {str(row.get("call_id")) for row in raw_calls}
    missing = set(selected_calls or ()) - known
    if missing:
        raise ValueError(f"Unknown selected calls: {sorted(missing)}")

    audio_output = output_packet / "audio"
    audio_output.mkdir(parents=True, exist_ok=True)
    calls: list[dict] = []
    total_duration = 0.0
    for raw in raw_calls:
        call_id = str(raw["call_id"])
        if selected_calls and call_id not in selected_calls:
            continue
        source_audio = (source_packet / str(raw["audio_file"])).resolve()
        if not source_audio.is_file():
            raise FileNotFoundError(source_audio)
        source_digest = _sha256(source_audio)
        reference_source_id = str(raw.get("source_id") or "")
        if reference_source_id != source_digest[:16]:
            raise ValueError(f"{call_id} source packet hash does not match its audio")

        processed_audio = processed_audio_dir / source_audio.name
        if not processed_audio.is_file():
            raise FileNotFoundError(processed_audio)
        processed_digest = _sha256(processed_audio)
        destination = audio_output / f"{call_id}.wav"
        shutil.copyfile(processed_audio, destination)
        if _sha256(destination) != processed_digest:
            raise RuntimeError(f"{call_id} processed audio copy failed verification")
        duration = _duration_sec(destination)
        total_duration += duration
        calls.append(
            {
                "call_id": call_id,
                "source_id": processed_digest[:16],
                "audio_file": f"audio/{destination.name}",
                "audio_duration_sec": round(duration, 3),
                "preprocessing_provenance": {
                    "reference_source_id": reference_source_id,
                    "source_audio_sha256": source_digest,
                    "processed_audio_sha256": processed_digest,
                    "transform": transform,
                },
                **(
                    {
                        "reference_clip_provenance": dict(
                            raw["clip_provenance"]
                        )
                    }
                    if isinstance(raw.get("clip_provenance"), dict)
                    else {}
                ),
            }
        )
    if not calls:
        raise ValueError("No calls selected")

    output = {
        "schema_version": 1,
        "private": True,
        "targeted": bool(manifest.get("targeted", False)),
        "contains_audio": True,
        "contains_transcript_pii": False,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection": {
            "strategy": "preprocessed_audio_candidate_v1",
            "source_packet": source_packet.name,
            "transform": transform,
        },
        "model_names": [],
        "call_count": len(calls),
        "audio_duration_sec": round(total_duration, 3),
        "calls": calls,
    }
    _write(output_packet / "tasks.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a source-verified private packet from preprocessed WAV files"
    )
    parser.add_argument("--source-packet", type=Path, required=True)
    parser.add_argument("--processed-audio-dir", type=Path, required=True)
    parser.add_argument("--output-packet", type=Path, required=True)
    parser.add_argument("--transform", required=True)
    parser.add_argument("--call", action="append", dest="calls")
    args = parser.parse_args()
    result = build_preprocessed_packet(
        source_packet=args.source_packet,
        processed_audio_dir=args.processed_audio_dir,
        output_packet=args.output_packet,
        transform=args.transform,
        selected_calls=set(args.calls or ()),
    )
    print(
        json.dumps(
            {
                "output_packet": str(args.output_packet.resolve()),
                "call_count": result["call_count"],
                "audio_duration_sec": result["audio_duration_sec"],
                "transform": args.transform,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
