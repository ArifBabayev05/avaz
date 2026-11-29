from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from azcall.voice_roles import LocalSpeakerEmbedder


def _files(tsv: Path, audio_dir: Path, gender: str, limit: int) -> list[Path]:
    rows: list[tuple[str, int]] = []
    with tsv.open("r", encoding="utf-8", newline="") as stream:
        for raw in csv.reader(stream, delimiter="\t"):
            if len(raw) < 7 or raw[6].strip().upper() != gender:
                continue
            duration_samples = int(raw[5])
            if 4 * 16000 <= duration_samples <= 10 * 16000:
                rows.append((raw[1], duration_samples))
    rows.sort(
        key=lambda row: hashlib.sha256(
            f"azcall-speaker-audit-v1:{row[0]}".encode()
        ).hexdigest()
    )
    selected = [audio_dir / filename for filename, _ in rows[:limit]]
    missing = [str(path) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cohort audio: {missing[:3]}")
    return selected


def _similarities(left: list[np.ndarray], right: list[np.ndarray], *, same: bool) -> list[float]:
    values: list[float] = []
    for left_index, left_value in enumerate(left):
        for right_index, right_value in enumerate(right):
            if same and right_index <= left_index:
                continue
            values.append(float(np.dot(left_value, right_value)))
    return values


def _summary(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": round(float(np.mean(values)), 4),
        "minimum": round(float(np.min(values)), 4),
        "maximum": round(float(np.max(values)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument(
        "--group",
        action="append",
        nargs=4,
        metavar=("NAME", "TSV", "AUDIO_DIR", "GENDER"),
        required=True,
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    embedder = LocalSpeakerEmbedder(args.embedding_model, num_threads=4)
    cohorts: dict[str, list[np.ndarray]] = {}
    metadata: dict[str, dict] = {}
    for name, raw_tsv, raw_audio_dir, raw_gender in args.group:
        paths = _files(
            Path(raw_tsv), Path(raw_audio_dir), raw_gender.upper(), args.samples
        )
        cohorts[name] = [embedder.embed_audio(path) for path in paths]
        metadata[name] = {
            "gender": raw_gender.upper(),
            "sample_count": len(paths),
            "contains_embeddings": False,
        }

    within = {
        name: _summary(_similarities(values, values, same=True))
        for name, values in cohorts.items()
    }
    between: dict[str, dict] = {}
    names = list(cohorts)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            between[f"{left_name}__{right_name}"] = _summary(
                _similarities(cohorts[left_name], cohorts[right_name], same=False)
            )
    result = {
        "schema_version": 1,
        "research_only": True,
        "cohorts": metadata,
        "within_cohort_cosine": within,
        "between_cohort_cosine": between,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
