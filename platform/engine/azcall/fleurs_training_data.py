from __future__ import annotations

import csv
import hashlib
import json
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

import requests

from .audio import load_pcm16_mono


FLEURS_REPOSITORY = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_LICENSE = "CC-BY-4.0"
FLEURS_URL = "https://huggingface.co/datasets/google/fleurs"
WHISPER_MAX_DURATION_SEC = 30.0


@dataclass(frozen=True, slots=True)
class FleursFileSpec:
    relative_path: str
    size: int
    sha256: str

    @property
    def filename(self) -> str:
        return PurePosixPath(self.relative_path).name


FLEURS_FILES: tuple[FleursFileSpec, ...] = (
    FleursFileSpec(
        "data/az_az/train.tsv",
        1_741_553,
        "de0d7fb2c2a5240d0cf9cda27d09b48a7f3c5f5156733da5ab4e79c246519be1",
    ),
    FleursFileSpec(
        "data/az_az/dev.tsv",
        256_051,
        "140e249bd9268e0d81d524530b184875e11f3432256f0b3bf6ad0b5ca5695a59",
    ),
    FleursFileSpec(
        "data/az_az/audio/train.tar.gz",
        1_603_851_494,
        "259e6d57cb34d52a63aa028c21b55b36af38489bfc0a54c38850aca15341fc07",
    ),
    FleursFileSpec(
        "data/az_az/audio/dev.tar.gz",
        246_988_270,
        "98d0a64d7b5eb5372160bc17e45bee9228da784e6137203770a7b2e00272d21d",
    ),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _download_url(spec: FleursFileSpec, revision: str) -> str:
    return (
        f"https://huggingface.co/datasets/{FLEURS_REPOSITORY}/resolve/"
        f"{revision}/{spec.relative_path}?download=true"
    )


def download_fleurs_files(
    download_dir: str | Path,
    *,
    revision: str = FLEURS_REVISION,
    file_specs: Iterable[FleursFileSpec] = FLEURS_FILES,
    session=requests,
) -> list[dict]:
    destination_root = Path(download_dir).resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for spec in file_specs:
        destination = destination_root / spec.filename
        if destination.exists():
            if not destination.is_file():
                raise FileExistsError(f"Dataset target is not a file: {destination}")
            if destination.stat().st_size != spec.size:
                raise ValueError(
                    f"Existing FLEURS file has unexpected size: {destination}"
                )
            if _sha256_file(destination) != spec.sha256:
                raise ValueError(
                    f"Existing FLEURS file has unexpected SHA-256: {destination}"
                )
            results.append(
                {
                    "filename": spec.filename,
                    "size": spec.size,
                    "sha256": spec.sha256,
                    "status": "verified_existing",
                }
            )
            continue

        partial = destination.with_suffix(destination.suffix + ".part")
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset > spec.size:
            raise ValueError(f"Partial FLEURS file is larger than expected: {partial}")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with session.get(
            _download_url(spec, revision),
            headers=headers,
            stream=True,
            timeout=(10, 120),
        ) as response:
            response.raise_for_status()
            if offset and response.status_code != 206:
                raise RuntimeError(
                    f"Server refused resumable download for {spec.filename}"
                )
            mode = "ab" if offset else "wb"
            with partial.open(mode) as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        if partial.stat().st_size != spec.size:
            raise ValueError(f"Downloaded FLEURS file has unexpected size: {partial}")
        observed_digest = _sha256_file(partial)
        if observed_digest != spec.sha256:
            raise ValueError(f"Downloaded FLEURS file has unexpected SHA-256: {partial}")
        os.replace(partial, destination)
        results.append(
            {
                "filename": spec.filename,
                "size": spec.size,
                "sha256": spec.sha256,
                "status": "downloaded_and_verified",
            }
        )
    return results


def verify_fleurs_files(
    download_dir: str | Path,
    *,
    file_specs: Iterable[FleursFileSpec] = FLEURS_FILES,
) -> dict[str, Path]:
    download_root = Path(download_dir).resolve()
    verified: dict[str, Path] = {}
    for spec in file_specs:
        path = download_root / spec.filename
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != spec.size or _sha256_file(path) != spec.sha256:
            raise ValueError(f"FLEURS file integrity check failed: {path}")
        verified[spec.filename] = path
    return verified


def _safe_members(archive: tarfile.TarFile, split: str) -> list[tarfile.TarInfo]:
    members: list[tarfile.TarInfo] = []
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe path in FLEURS archive: {member.name}")
        if not path.parts or path.parts[0] != split:
            raise ValueError(f"Unexpected root in FLEURS archive: {member.name}")
        if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
            raise ValueError(f"Unsupported entry in FLEURS archive: {member.name}")
        if member.isfile() and path.suffix.casefold() != ".wav":
            raise ValueError(f"Unexpected file in FLEURS archive: {member.name}")
        members.append(member)
    return members


def extract_fleurs_audio(
    download_dir: str | Path,
    output_dir: str | Path,
    *,
    file_specs: Iterable[FleursFileSpec] = FLEURS_FILES,
) -> dict:
    files = verify_fleurs_files(download_dir, file_specs=file_specs)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    for split in ("train", "dev"):
        archive_path = files[f"{split}.tar.gz"]
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive, split)
            archive.extractall(output, members=members, filter="data")
            split_counts[split] = sum(member.isfile() for member in members)
    report = {
        "schema_version": 1,
        "dataset": FLEURS_REPOSITORY,
        "configuration": "az_az",
        "revision": FLEURS_REVISION,
        "license": FLEURS_LICENSE,
        "split_audio_counts": split_counts,
        "archive_integrity_verified": True,
        "safe_path_validation": True,
    }
    _write_json(output / "extraction_manifest.json", report)
    return report


def _tsv_rows(path: Path, split: str) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        for line_number, raw in enumerate(csv.reader(source, delimiter="\t"), start=1):
            if len(raw) not in {6, 7}:
                raise ValueError(
                    f"FLEURS {split} TSV line {line_number} has {len(raw)} columns"
                )
            text = " ".join(raw[2].strip().split())
            normalized_text = " ".join(raw[3].strip().split()).casefold()
            if not raw[0].strip() or not raw[1].strip() or not text or not normalized_text:
                raise ValueError(f"FLEURS {split} TSV line {line_number} is incomplete")
            rows.append(
                {
                    "sentence_id": raw[0].strip(),
                    "audio_file": raw[1].strip(),
                    "text": text,
                    "normalized_text": normalized_text,
                    "sample_count": int(raw[-2]),
                    "gender": raw[-1].strip(),
                }
            )
    return rows


def build_fleurs_training_input(
    dataset_root: str | Path,
    *,
    file_specs: Iterable[FleursFileSpec] = FLEURS_FILES,
) -> dict:
    root = Path(dataset_root).resolve()
    downloads = root / "downloads"
    audio_root = root / "source_audio"
    files = verify_fleurs_files(downloads, file_specs=file_specs)
    extraction = json.loads(
        (audio_root / "extraction_manifest.json").read_text(encoding="utf-8")
    )
    if extraction.get("revision") != FLEURS_REVISION:
        raise ValueError("FLEURS extraction revision mismatch")

    rows_by_split: dict[str, list[dict]] = {}
    observed_audio_files: set[str] = set()
    normalized_texts: dict[str, set[str]] = {}
    output_rows: list[dict] = []
    durations: dict[str, float] = {}
    included_counts: dict[str, int] = {}
    excluded_too_long: list[dict] = []
    for upstream_split, output_split in (("train", "train"), ("dev", "validation")):
        rows = _tsv_rows(files[f"{upstream_split}.tsv"], upstream_split)
        rows_by_split[upstream_split] = rows
        normalized_texts[upstream_split] = {
            row["normalized_text"] for row in rows
        }
        durations[upstream_split] = 0.0
        included_counts[upstream_split] = 0
        for row in rows:
            if row["audio_file"] in observed_audio_files:
                raise ValueError(f"FLEURS audio appears in multiple splits: {row['audio_file']}")
            observed_audio_files.add(row["audio_file"])
            audio = audio_root / upstream_split / row["audio_file"]
            if not audio.is_file():
                raise FileNotFoundError(audio)
            declared_duration = row["sample_count"] / 16000.0
            if declared_duration > WHISPER_MAX_DURATION_SEC:
                excluded_too_long.append(
                    {
                        "upstream_split": upstream_split,
                        "sentence_id": row["sentence_id"],
                        "audio_file": row["audio_file"],
                        "duration_sec": round(declared_duration, 6),
                        "reason": "above_whisper_30_second_input_limit_without_word_timestamps",
                    }
                )
                continue
            samples, sample_rate = load_pcm16_mono(audio)
            if sample_rate != 16000:
                raise ValueError(f"Unexpected FLEURS WAV sample rate: {audio}")
            if samples.size != row["sample_count"]:
                raise ValueError(f"FLEURS TSV/WAV duration mismatch: {audio}")
            duration = samples.size / sample_rate
            durations[upstream_split] += duration
            included_counts[upstream_split] += 1
            output_rows.append(
                {
                    "example_id": (
                        f"fleurs-{upstream_split}-{row['sentence_id']}-"
                        f"{Path(row['audio_file']).stem}"
                    ),
                    "source_group_id": f"fleurs-recording:{row['audio_file']}",
                    "audio_path": (
                        Path("source_audio") / upstream_split / row["audio_file"]
                    ).as_posix(),
                    "audio_sha256": _sha256_file(audio),
                    "text": row["text"],
                    "split": output_split,
                    "label_origin": "public_human_reference",
                    "gold_used": False,
                    "source": {
                        "dataset": FLEURS_REPOSITORY,
                        "configuration": "az_az",
                        "upstream_split": upstream_split,
                        "sentence_id": row["sentence_id"],
                        "gender": row["gender"],
                    },
                }
            )

    text_overlap = normalized_texts["train"] & normalized_texts["dev"]
    if text_overlap:
        raise ValueError(
            f"FLEURS normalized transcripts overlap across train/dev: {len(text_overlap)}"
        )
    input_manifest = root / "input.jsonl"
    temporary = input_manifest.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in output_rows
        ),
        encoding="utf-8",
    )
    temporary.replace(input_manifest)
    report = {
        "schema_version": 1,
        "dataset": FLEURS_REPOSITORY,
        "configuration": "az_az",
        "revision": FLEURS_REVISION,
        "license": FLEURS_LICENSE,
        "url": FLEURS_URL,
        "source_group_granularity": (
            "recording; the official TSV does not expose speaker/session IDs"
        ),
        "split_strategy": "official_train_dev",
        "splits": {
            "train": {
                "upstream_record_count": len(rows_by_split["train"]),
                "record_count": included_counts["train"],
                "duration_hours": round(durations["train"] / 3600.0, 6),
            },
            "validation": {
                "upstream_record_count": len(rows_by_split["dev"]),
                "record_count": included_counts["dev"],
                "duration_hours": round(durations["dev"] / 3600.0, 6),
            },
        },
        "maximum_training_duration_sec": WHISPER_MAX_DURATION_SEC,
        "excluded_too_long_count": len(excluded_too_long),
        "excluded_too_long": excluded_too_long,
        "normalized_text_overlap_count": 0,
        "audio_filename_overlap_count": 0,
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": _sha256_file(input_manifest),
        "gold_used": False,
        "representative_holdout_contamination_checked": False,
        "next_step": "Run the protected public telephony training-set builder.",
    }
    _write_json(root / "source_manifest.json", report)
    return report


def prepare_fleurs_training_data(dataset_root: str | Path) -> dict:
    root = Path(dataset_root).resolve()
    downloads = download_fleurs_files(root / "downloads")
    extraction = extract_fleurs_audio(root / "downloads", root / "source_audio")
    source_manifest = build_fleurs_training_input(root)
    return {
        "schema_version": 1,
        "downloads": downloads,
        "extraction": extraction,
        "source_manifest": source_manifest,
    }
