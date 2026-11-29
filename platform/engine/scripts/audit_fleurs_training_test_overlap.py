from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from azcall.quality import normalized_words


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def audit(*, training_set: Path, test_packet: Path, test_audio_dir: Path) -> dict:
    training_manifest = json.loads(
        (training_set / "manifest.json").read_text(encoding="utf-8")
    )
    training_rows = _jsonl(training_set / "train.jsonl") + _jsonl(
        training_set / "validation.jsonl"
    )
    training_audio_hashes = {
        str(row["source_audio_sha256"]) for row in training_rows
    }
    training_filenames = {
        str(row["source_group_id"]).removeprefix("fleurs-recording:")
        for row in training_rows
    }
    training_texts = {
        tuple(normalized_words(str(row["text"]))) for row in training_rows
    }

    packet_manifest = json.loads(
        (test_packet / "tasks.json").read_text(encoding="utf-8")
    )
    test_rows: list[dict] = []
    for call in packet_manifest.get("calls", []):
        call_id = str(call["call_id"])
        gold = json.loads(
            (test_packet / str(call["gold_file"])).read_text(encoding="utf-8")
        )
        source = gold.get("source", {})
        filename = str(source.get("original_audio_file") or "").strip()
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Unsafe or missing FLEURS filename for {call_id}")
        audio_path = test_audio_dir / filename
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        reference = " ".join(
            str(segment.get("text") or "") for segment in gold.get("segments", [])
        )
        test_rows.append(
            {
                "call_id": call_id,
                "filename": filename,
                "source_audio_sha256": _sha256(audio_path),
                "normalized_text": tuple(normalized_words(reference)),
            }
        )

    audio_overlap = sorted(
        row["call_id"]
        for row in test_rows
        if row["source_audio_sha256"] in training_audio_hashes
    )
    filename_overlap = sorted(
        row["call_id"] for row in test_rows if row["filename"] in training_filenames
    )
    text_overlap = sorted(
        row["call_id"]
        for row in test_rows
        if row["normalized_text"] in training_texts
    )
    contamination = bool(audio_overlap or filename_overlap)
    return {
        "schema_version": 1,
        "audit": "fleurs_training_vs_public_test_overlap",
        "training_input_fingerprint_sha256": training_manifest.get(
            "input_fingerprint_sha256"
        ),
        "packet_manifest_sha256": _canonical_sha256(packet_manifest),
        "training_source_count": len(training_audio_hashes),
        "test_source_count": len(test_rows),
        "test_source_set_sha256": _canonical_sha256(
            [
                {
                    "call_id": row["call_id"],
                    "source_audio_sha256": row["source_audio_sha256"],
                }
                for row in sorted(test_rows, key=lambda item: item["call_id"])
            ]
        ),
        "audio_sha256_overlap_count": len(audio_overlap),
        "audio_sha256_overlap_call_ids": audio_overlap,
        "original_filename_overlap_count": len(filename_overlap),
        "original_filename_overlap_call_ids": filename_overlap,
        "normalized_text_overlap_count": len(text_overlap),
        "normalized_text_overlap_call_ids": text_overlap,
        "training_contamination": contamination,
        "independent_audio_pass": not contamination,
        "accuracy_claim": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit FLEURS training/public-test source independence"
    )
    parser.add_argument("--training-set", required=True)
    parser.add_argument("--test-packet", required=True)
    parser.add_argument("--test-audio-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = audit(
        training_set=Path(args.training_set).resolve(),
        test_packet=Path(args.test_packet).resolve(),
        test_audio_dir=Path(args.test_audio_dir).resolve(),
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
