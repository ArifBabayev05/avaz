from __future__ import annotations

import hashlib
import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .audio import load_pcm16_mono, resample_swr


SUPPORTED_VARIANTS = ("bandlimited", "mulaw", "noisy")


@dataclass(frozen=True, slots=True)
class PublicTrainingRecord:
    example_id: str
    source_group_id: str
    audio_path: Path
    audio_sha256: str
    text: str
    label_origin: str
    split: str | None


@dataclass(frozen=True, slots=True)
class ProtectedSources:
    source_ids: frozenset[str]
    audio_sha256: frozenset[str]
    packet_paths: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _clean_text(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def load_protected_sources(packet_paths: Iterable[str | Path]) -> ProtectedSources:
    source_ids: set[str] = set()
    audio_digests: set[str] = set()
    resolved_packets: list[str] = []
    for raw_path in packet_paths:
        packet = Path(raw_path).resolve()
        tasks_path = packet / "tasks.json"
        if not tasks_path.is_file():
            raise FileNotFoundError(f"Protected packet has no tasks.json: {packet}")
        manifest = json.loads(tasks_path.read_text(encoding="utf-8"))
        calls = manifest.get("calls")
        if not isinstance(calls, list):
            raise ValueError(f"Protected packet calls must be a list: {tasks_path}")
        for call in calls:
            if not isinstance(call, dict):
                raise ValueError(f"Invalid call in protected packet: {tasks_path}")
            for candidate in (
                call.get("source_id"),
                (call.get("clip_provenance") or {}).get("original_source_id"),
                (call.get("reference_clip_provenance") or {}).get(
                    "original_source_id"
                ),
            ):
                cleaned = _clean_text(candidate)
                if cleaned:
                    source_ids.add(cleaned)
            relative_audio = call.get("audio_file")
            if relative_audio:
                audio_path = packet / str(relative_audio)
                if not audio_path.is_file():
                    raise FileNotFoundError(
                        f"Protected packet audio is missing: {audio_path}"
                    )
                audio_digests.add(_sha256_file(audio_path))
        resolved_packets.append(str(packet))
    return ProtectedSources(
        source_ids=frozenset(source_ids),
        audio_sha256=frozenset(audio_digests),
        packet_paths=tuple(sorted(resolved_packets)),
    )


def read_public_records(manifest_path: str | Path) -> list[PublicTrainingRecord]:
    manifest = Path(manifest_path).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    rows: list[PublicTrainingRecord] = []
    seen_example_ids: set[str] = set()
    seen_audio: set[str] = set()
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        try:
            raw = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number} of {manifest}"
            ) from error
        if not isinstance(raw, dict):
            raise ValueError(f"Manifest line {line_number} must be an object")
        source_group_id = _clean_text(raw.get("source_group_id"))
        text = _clean_text(raw.get("text"))
        audio_value = _clean_text(raw.get("audio_path"))
        if not source_group_id or not text or not audio_value:
            raise ValueError(
                f"Manifest line {line_number} requires source_group_id, audio_path and text"
            )
        audio_path = Path(audio_value)
        if not audio_path.is_absolute():
            audio_path = manifest.parent / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio on manifest line {line_number} is missing: {audio_path}"
            )
        audio_sha256 = _sha256_file(audio_path)
        expected_digest = _clean_text(raw.get("audio_sha256")).lower()
        if expected_digest and expected_digest != audio_sha256:
            raise ValueError(
                f"audio_sha256 mismatch on manifest line {line_number}"
            )
        if audio_sha256 in seen_audio:
            raise ValueError(
                f"Duplicate source audio on manifest line {line_number}: {audio_sha256}"
            )
        supplied_example_id = _clean_text(raw.get("example_id"))
        example_id = supplied_example_id or _canonical_digest(
            {
                "audio_sha256": audio_sha256,
                "source_group_id": source_group_id,
                "text": text,
            }
        )[:20]
        if example_id in seen_example_ids:
            raise ValueError(f"Duplicate example_id on manifest line {line_number}")
        label_origin = _clean_text(raw.get("label_origin")) or "public_reference"
        declared_gold = raw.get("gold_used")
        if declared_gold is not None and declared_gold is not False:
            raise ValueError(
                f"Gold-labelled input is forbidden in the public training manifest "
                f"(line {line_number})"
            )
        if label_origin.casefold() in {
            "gold",
            "owner_gold",
            "owner-reviewed",
            "owner_reviewed",
        }:
            raise ValueError(
                f"Owner Gold is forbidden in the public training manifest (line {line_number})"
            )
        supplied_split = _clean_text(raw.get("split")).casefold()
        if supplied_split and supplied_split not in {"train", "validation"}:
            raise ValueError(
                f"Manifest line {line_number} split must be train or validation"
            )
        rows.append(
            PublicTrainingRecord(
                example_id=example_id,
                source_group_id=source_group_id,
                audio_path=audio_path,
                audio_sha256=audio_sha256,
                text=text,
                label_origin=label_origin,
                split=supplied_split or None,
            )
        )
        seen_example_ids.add(example_id)
        seen_audio.add(audio_sha256)
    if not rows:
        raise ValueError("Public training manifest is empty")
    if len({row.source_group_id for row in rows}) < 2:
        raise ValueError("At least two independent source groups are required")
    return rows


def resolve_splits(
    records: Sequence[PublicTrainingRecord],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[dict[str, str], str]:
    explicit = [record for record in records if record.split is not None]
    if explicit and len(explicit) != len(records):
        raise ValueError("Either every public record must supply split or none may supply it")
    if not explicit:
        return (
            source_group_split(
                records, validation_fraction=validation_fraction, seed=seed
            ),
            "deterministic_source_group_hash",
        )
    by_source: dict[str, str] = {}
    for record in records:
        assert record.split is not None
        previous = by_source.setdefault(record.source_group_id, record.split)
        if previous != record.split:
            raise ValueError(
                f"Explicit split leaks source group {record.source_group_id} across splits"
            )
    if set(by_source.values()) != {"train", "validation"}:
        raise ValueError("Explicit manifest must contain both train and validation splits")
    return by_source, "explicit_upstream_split"


def source_group_split(
    records: Sequence[PublicTrainingRecord],
    *,
    validation_fraction: float,
    seed: int,
) -> dict[str, str]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    source_ids = sorted({record.source_group_id for record in records})
    if len(source_ids) < 2:
        raise ValueError("At least two independent source groups are required")
    ranked = sorted(
        source_ids,
        key=lambda source_id: hashlib.sha256(
            f"{seed}\0{source_id}".encode("utf-8")
        ).hexdigest(),
    )
    validation_count = max(
        1, min(len(ranked) - 1, round(len(ranked) * validation_fraction))
    )
    validation = set(ranked[:validation_count])
    return {
        source_id: "validation" if source_id in validation else "train"
        for source_id in source_ids
    }


def _mu_law_roundtrip(signal: np.ndarray) -> np.ndarray:
    mu = 255.0
    clipped = np.clip(signal, -1.0, 1.0)
    compressed = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / math.log1p(mu)
    quantized = np.rint((compressed + 1.0) * 0.5 * mu) / mu * 2.0 - 1.0
    return (
        np.sign(quantized)
        * np.expm1(np.abs(quantized) * math.log1p(mu))
        / mu
    ).astype(np.float32)


def _deterministic_noise(signal: np.ndarray, *, seed: int, snr_db: float) -> np.ndarray:
    if not math.isfinite(snr_db) or snr_db <= 0:
        raise ValueError("snr_db must be a positive finite number")
    rms = float(np.sqrt(np.mean(np.square(signal), dtype=np.float64)))
    if rms <= 1e-8:
        return signal.copy()
    random = np.random.default_rng(seed)
    noise = random.standard_normal(signal.size).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(np.square(noise), dtype=np.float64)))
    target_noise_rms = rms / (10.0 ** (snr_db / 20.0))
    return np.clip(signal + noise * (target_noise_rms / noise_rms), -1.0, 1.0)


def render_telephony_variant(
    samples: np.ndarray,
    *,
    source_rate: int,
    variant: str,
    noise_seed: int,
    noise_snr_db: float,
) -> np.ndarray:
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported telephony variant: {variant}")
    signal = np.asarray(samples, dtype=np.float32).reshape(-1) / 32768.0
    narrowband = resample_swr(signal, source_rate, 8000)
    if variant == "mulaw":
        narrowband = _mu_law_roundtrip(narrowband)
    elif variant == "noisy":
        narrowband = _deterministic_noise(
            narrowband, seed=noise_seed, snr_db=noise_snr_db
        )
    rendered = resample_swr(narrowband, 8000, 16000)
    return np.clip(np.rint(rendered * 32768.0), -32768, 32767).astype("<i2")


def _write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _trim_public_speech(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove only obvious edge silence while keeping every spoken sample."""
    signal = np.asarray(samples, dtype="<i2").reshape(-1)
    if signal.size == 0:
        return signal
    magnitude = np.abs(signal.astype(np.int32))
    peak = int(magnitude.max(initial=0))
    if peak <= 0:
        return signal
    threshold = max(48, round(peak * 0.008))
    voiced = np.flatnonzero(magnitude >= threshold)
    if voiced.size == 0:
        return signal
    padding = round(sample_rate * 0.12)
    start = max(0, int(voiced[0]) - padding)
    end = min(signal.size, int(voiced[-1]) + padding + 1)
    return signal[start:end]


def _mix_public_conversation(
    first: np.ndarray,
    second: np.ndarray,
    *,
    sample_rate: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Create a deterministic two-speaker turn with bounded natural overlap."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    first_signal = np.asarray(first, dtype=np.float32).reshape(-1) / 32768.0
    second_signal = np.asarray(second, dtype=np.float32).reshape(-1) / 32768.0
    random = np.random.default_rng(seed)
    first_gain_db = float(random.uniform(-2.0, 1.0))
    second_gain_db = float(random.uniform(-2.0, 1.0))
    first_signal *= 10.0 ** (first_gain_db / 20.0)
    second_signal *= 10.0 ** (second_gain_db / 20.0)

    overlap_mode = bool(seed % 5)
    if overlap_mode:
        boundary_sec = -float(random.uniform(0.25, 1.15))
    else:
        boundary_sec = float(random.uniform(0.12, 0.55))
    second_start = max(0, first_signal.size + round(boundary_sec * sample_rate))
    size = max(first_signal.size, second_start + second_signal.size)
    mixed = np.zeros(size, dtype=np.float32)
    mixed[: first_signal.size] += first_signal
    mixed[second_start : second_start + second_signal.size] += second_signal
    peak = float(np.max(np.abs(mixed), initial=0.0))
    limiter_gain = 1.0 if peak <= 0.96 else 0.96 / peak
    mixed *= limiter_gain
    rendered = np.clip(np.rint(mixed * 32768.0), -32768, 32767).astype("<i2")
    return rendered, {
        "overlap": overlap_mode,
        "boundary_sec": round(boundary_sec, 6),
        "first_gain_db": round(first_gain_db, 4),
        "second_gain_db": round(second_gain_db, 4),
        "limiter_gain": round(limiter_gain, 6),
    }


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number} of {path} must be an object")
        rows.append(row)
    return rows


def validate_public_telephony_training_set(root_path: str | Path) -> dict:
    root = Path(root_path).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("strategy") != "public_source_independent_telephony_v1":
        raise ValueError("Unexpected public telephony training strategy")
    if manifest.get("gold_used") is not False:
        raise ValueError("Training manifest must explicitly state gold_used=false")
    if manifest.get("representative_holdout_contamination") is not False:
        raise ValueError(
            "Training manifest must explicitly state representative holdout contamination=false"
        )
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or not all(
        _clean_text(dataset.get(field)) for field in ("name", "version", "license", "url")
    ):
        raise ValueError("Training manifest has incomplete dataset provenance")
    protected = manifest.get("protected_holdouts")
    if not isinstance(protected, dict) or not protected.get("packet_paths"):
        raise ValueError("Training manifest has no protected holdout packets")
    if protected.get("source_id_overlap") or protected.get("audio_sha256_overlap"):
        raise ValueError("Training manifest records protected holdout contamination")

    split_rows: dict[str, list[dict]] = {}
    seen_example_ids: set[str] = set()
    seen_audio_sha256: set[str] = set()
    split_sources: dict[str, set[str]] = {}
    for split in ("train", "validation"):
        split_path = root / f"{split}.jsonl"
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        rows = _read_jsonl(split_path)
        if not rows:
            raise ValueError(f"Training split is empty: {split}")
        split_rows[split] = rows
        split_sources[split] = set()
        for row in rows:
            if row.get("split") != split:
                raise ValueError(f"Row split does not match {split}.jsonl")
            if row.get("gold_used") is not False:
                raise ValueError("Rendered training row must state gold_used=false")
            if row.get("dataset") != dataset:
                raise ValueError("Rendered training row dataset provenance mismatch")
            if int(row.get("sample_rate_hz", 0)) != 16000:
                raise ValueError("Rendered training audio must be 16 kHz")
            text = _clean_text(row.get("text"))
            source_group_id = _clean_text(row.get("source_group_id"))
            example_id = _clean_text(row.get("example_id"))
            relative_value = _clean_text(row.get("audio_file"))
            if not text or not source_group_id or not example_id or not relative_value:
                raise ValueError("Rendered training row is missing required fields")
            if example_id in seen_example_ids:
                raise ValueError(f"Duplicate rendered example_id: {example_id}")
            relative = Path(relative_value)
            if relative.is_absolute():
                raise ValueError("Rendered training audio path must be relative")
            audio = (root / relative).resolve()
            try:
                audio.relative_to(root)
            except ValueError as error:
                raise ValueError("Rendered training audio escapes the training root") from error
            if not audio.is_file():
                raise FileNotFoundError(audio)
            observed_digest = _sha256_file(audio)
            if observed_digest != _clean_text(row.get("audio_sha256")).lower():
                raise ValueError(f"Rendered audio SHA-256 mismatch: {example_id}")
            if observed_digest in seen_audio_sha256:
                raise ValueError(f"Duplicate rendered audio SHA-256: {observed_digest}")
            pcm16, sample_rate = load_pcm16_mono(audio)
            if sample_rate != 16000 or pcm16.size == 0:
                raise ValueError(f"Invalid rendered audio: {example_id}")
            observed_duration = pcm16.size / sample_rate
            if abs(observed_duration - float(row.get("duration_sec", 0.0))) > 1e-4:
                raise ValueError(f"Rendered audio duration mismatch: {example_id}")
            seen_example_ids.add(example_id)
            seen_audio_sha256.add(observed_digest)
            split_sources[split].add(source_group_id)

        expected = (manifest.get("splits") or {}).get(split, {})
        if len(rows) != int(expected.get("rendered_example_count", -1)):
            raise ValueError(f"Rendered example count mismatch for {split}")
        if len(split_sources[split]) != int(expected.get("source_group_count", -1)):
            raise ValueError(f"Source group count mismatch for {split}")

    leakage = sorted(split_sources["train"] & split_sources["validation"])
    if leakage:
        raise ValueError(f"Source groups leak across train and validation: {', '.join(leakage)}")
    return {
        "schema_version": 1,
        "status": "valid",
        "strategy": manifest["strategy"],
        "dataset": dataset,
        "input_fingerprint_sha256": manifest.get("input_fingerprint_sha256"),
        "configuration_fingerprint_sha256": manifest.get(
            "configuration_fingerprint_sha256"
        ),
        "train_example_count": len(split_rows["train"]),
        "validation_example_count": len(split_rows["validation"]),
        "train_source_group_count": len(split_sources["train"]),
        "validation_source_group_count": len(split_sources["validation"]),
        "gold_used": False,
        "representative_holdout_contamination": False,
    }


def build_public_telephony_training_set(
    *,
    input_manifest: str | Path,
    output_dir: str | Path,
    dataset_name: str,
    dataset_version: str,
    dataset_license: str,
    dataset_url: str,
    protected_packet_paths: Sequence[str | Path],
    extra_protected_source_ids: Iterable[str] = (),
    validation_fraction: float = 0.1,
    split_seed: int = 20260830,
    train_variants: Sequence[str] = SUPPORTED_VARIANTS,
    validation_variants: Sequence[str] = ("bandlimited",),
    noise_snr_db: float = 18.0,
    minimum_duration_sec: float = 0.25,
    maximum_duration_sec: float = 30.0,
) -> dict:
    dataset = {
        "name": _clean_text(dataset_name),
        "version": _clean_text(dataset_version),
        "license": _clean_text(dataset_license),
        "url": _clean_text(dataset_url),
    }
    if not all(dataset.values()):
        raise ValueError("Dataset name, version, license and URL are required")
    if not protected_packet_paths:
        raise ValueError("At least one protected holdout packet is required")
    if minimum_duration_sec <= 0 or maximum_duration_sec <= minimum_duration_sec:
        raise ValueError("Invalid duration bounds")
    train_variants = tuple(dict.fromkeys(train_variants))
    validation_variants = tuple(dict.fromkeys(validation_variants))
    if not train_variants or not validation_variants:
        raise ValueError("Train and validation variants cannot be empty")
    unknown = (set(train_variants) | set(validation_variants)) - set(
        SUPPORTED_VARIANTS
    )
    if unknown:
        raise ValueError(f"Unsupported telephony variants: {', '.join(sorted(unknown))}")

    records = read_public_records(input_manifest)
    protected = load_protected_sources(protected_packet_paths)
    protected_ids = set(protected.source_ids)
    protected_ids.update(
        cleaned
        for raw in extra_protected_source_ids
        if (cleaned := _clean_text(raw))
    )
    source_overlap = sorted(
        {record.source_group_id for record in records} & protected_ids
    )
    audio_overlap = sorted(
        {record.audio_sha256 for record in records} & set(protected.audio_sha256)
    )
    if source_overlap or audio_overlap:
        details = []
        if source_overlap:
            details.append(f"source IDs: {', '.join(source_overlap)}")
        if audio_overlap:
            details.append(f"audio SHA-256: {', '.join(audio_overlap)}")
        raise ValueError("Protected holdout contamination detected (" + "; ".join(details) + ")")

    split_by_source, split_strategy = resolve_splits(
        records, validation_fraction=validation_fraction, seed=split_seed
    )
    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    output_rows: dict[str, list[dict]] = {"train": [], "validation": []}
    input_fingerprint_rows: list[dict] = []
    durations: list[float] = []
    for record in sorted(records, key=lambda row: (row.source_group_id, row.example_id)):
        pcm16, source_rate = load_pcm16_mono(record.audio_path)
        duration = pcm16.size / source_rate
        if not minimum_duration_sec <= duration <= maximum_duration_sec:
            raise ValueError(
                f"Audio duration for {record.example_id} is {duration:.3f}s; expected "
                f"{minimum_duration_sec:.3f}-{maximum_duration_sec:.3f}s"
            )
        durations.append(duration)
        split = split_by_source[record.source_group_id]
        variants = train_variants if split == "train" else validation_variants
        input_fingerprint_rows.append(
            {
                "audio_sha256": record.audio_sha256,
                "example_id": record.example_id,
                "label_origin": record.label_origin,
                "split": record.split,
                "source_group_id": record.source_group_id,
                "text": record.text,
            }
        )
        for variant in variants:
            noise_seed = int(
                hashlib.sha256(
                    f"{split_seed}\0{record.audio_sha256}\0{variant}".encode("ascii")
                ).hexdigest()[:16],
                16,
            )
            rendered = render_telephony_variant(
                pcm16,
                source_rate=source_rate,
                variant=variant,
                noise_seed=noise_seed,
                noise_snr_db=noise_snr_db,
            )
            safe_group = hashlib.sha256(
                record.source_group_id.encode("utf-8")
            ).hexdigest()[:12]
            relative_audio = (
                Path("audio")
                / split
                / safe_group
                / f"{record.example_id}-{variant}.wav"
            )
            destination = output / relative_audio
            _write_wav(destination, rendered)
            output_rows[split].append(
                {
                    "schema_version": 1,
                    "example_id": f"{record.example_id}-{variant}",
                    "source_example_id": record.example_id,
                    "source_group_id": record.source_group_id,
                    "source_audio_sha256": record.audio_sha256,
                    "split": split,
                    "variant": variant,
                    "audio_file": relative_audio.as_posix(),
                    "audio_sha256": _sha256_file(destination),
                    "sample_rate_hz": 16000,
                    "duration_sec": round(rendered.size / 16000.0, 6),
                    "text": record.text,
                    "label_origin": record.label_origin,
                    "dataset": dataset,
                    "gold_used": False,
                }
            )

    for split, rows in output_rows.items():
        _write_jsonl(output / f"{split}.jsonl", rows)
    train_sources = {
        row["source_group_id"] for row in output_rows["train"]
    }
    validation_sources = {
        row["source_group_id"] for row in output_rows["validation"]
    }
    overlap = sorted(train_sources & validation_sources)
    if overlap:
        raise AssertionError(f"Source-group split leaked: {', '.join(overlap)}")

    configuration = {
        "strategy": "public_source_independent_telephony_v1",
        "split_seed": split_seed,
        "split_strategy": split_strategy,
        "validation_fraction": validation_fraction,
        "train_variants": list(train_variants),
        "validation_variants": list(validation_variants),
        "noise_snr_db": noise_snr_db,
        "target_sample_rate_hz": 16000,
        "telephony_bandwidth_hz": 8000,
        "minimum_duration_sec": minimum_duration_sec,
        "maximum_duration_sec": maximum_duration_sec,
    }
    report = {
        "schema_version": 1,
        "strategy": configuration["strategy"],
        "dataset": dataset,
        "input_manifest": str(Path(input_manifest).resolve()),
        "input_fingerprint_sha256": _canonical_digest(input_fingerprint_rows),
        "configuration": configuration,
        "configuration_fingerprint_sha256": _canonical_digest(configuration),
        "source_record_count": len(records),
        "source_group_count": len(split_by_source),
        "source_duration_sec": round(sum(durations), 6),
        "splits": {
            "train": {
                "source_group_count": len(train_sources),
                "source_record_count": sum(
                    split_by_source[row.source_group_id] == "train" for row in records
                ),
                "rendered_example_count": len(output_rows["train"]),
            },
            "validation": {
                "source_group_count": len(validation_sources),
                "source_record_count": sum(
                    split_by_source[row.source_group_id] == "validation"
                    for row in records
                ),
                "rendered_example_count": len(output_rows["validation"]),
            },
        },
        "protected_holdouts": {
            "packet_paths": list(protected.packet_paths),
            "protected_source_id_count": len(protected_ids),
            "protected_audio_sha256_count": len(protected.audio_sha256),
            "source_id_overlap": [],
            "audio_sha256_overlap": [],
        },
        "gold_used": False,
        "representative_holdout_contamination": False,
        "production_eligible": False,
        "accuracy_claim": None,
        "next_gate": (
            "Train a candidate, freeze it, then score complete independently adjudicated "
            "representative calls before considering promotion."
        ),
    }
    _write_json(output / "manifest.json", report)
    validate_public_telephony_training_set(output)
    return report


def build_public_conversation_training_set(
    *,
    input_manifest: str | Path,
    output_dir: str | Path,
    dataset_name: str,
    dataset_version: str,
    dataset_license: str,
    dataset_url: str,
    protected_packet_paths: Sequence[str | Path],
    extra_protected_source_ids: Iterable[str] = (),
    split_seed: int = 20260831,
    train_conversation_variants: Sequence[str] = SUPPORTED_VARIANTS,
    validation_conversation_variants: Sequence[str] = ("bandlimited",),
    include_single_bandlimited: bool = True,
    noise_snr_db: float = 18.0,
    maximum_duration_sec: float = 29.5,
) -> dict:
    """Build source-isolated two-speaker mixtures from public human transcripts.

    Each source recording is used in at most one synthetic conversation. Explicit
    upstream train/validation splits remain authoritative, so no constituent
    recording can leak across the held-out split. The transcript order follows
    utterance start order, including the bounded overlap variants.
    """
    dataset = {
        "name": _clean_text(dataset_name),
        "version": _clean_text(dataset_version),
        "license": _clean_text(dataset_license),
        "url": _clean_text(dataset_url),
    }
    if not all(dataset.values()):
        raise ValueError("Dataset name, version, license and URL are required")
    if not protected_packet_paths:
        raise ValueError("At least one protected holdout packet is required")
    if maximum_duration_sec <= 1.0 or maximum_duration_sec > 30.0:
        raise ValueError("maximum_duration_sec must be in (1, 30]")
    train_conversation_variants = tuple(dict.fromkeys(train_conversation_variants))
    validation_conversation_variants = tuple(
        dict.fromkeys(validation_conversation_variants)
    )
    if not train_conversation_variants or not validation_conversation_variants:
        raise ValueError("Conversation variants cannot be empty")
    unknown = (
        set(train_conversation_variants) | set(validation_conversation_variants)
    ) - set(SUPPORTED_VARIANTS)
    if unknown:
        raise ValueError(
            f"Unsupported telephony variants: {', '.join(sorted(unknown))}"
        )

    records = read_public_records(input_manifest)
    if any(record.split is None for record in records):
        raise ValueError(
            "Synthetic conversation training requires explicit train/validation splits"
        )
    split_by_source, split_strategy = resolve_splits(
        records, validation_fraction=0.1, seed=split_seed
    )
    protected = load_protected_sources(protected_packet_paths)
    protected_ids = set(protected.source_ids)
    protected_ids.update(
        cleaned
        for raw in extra_protected_source_ids
        if (cleaned := _clean_text(raw))
    )
    source_overlap = sorted(
        {record.source_group_id for record in records} & protected_ids
    )
    audio_overlap = sorted(
        {record.audio_sha256 for record in records} & set(protected.audio_sha256)
    )
    if source_overlap or audio_overlap:
        details = []
        if source_overlap:
            details.append(f"source IDs: {', '.join(source_overlap)}")
        if audio_overlap:
            details.append(f"audio SHA-256: {', '.join(audio_overlap)}")
        raise ValueError(
            "Protected holdout contamination detected (" + "; ".join(details) + ")"
        )

    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, tuple[PublicTrainingRecord, np.ndarray]] = {}
    source_durations: list[float] = []
    for record in records:
        pcm16, sample_rate = load_pcm16_mono(record.audio_path)
        trimmed = _trim_public_speech(pcm16, sample_rate)
        rendered = resample_swr(trimmed, sample_rate, 16000)
        pcm16_16k = np.clip(
            np.rint(np.asarray(rendered, dtype=np.float32)), -32768, 32767
        ).astype("<i2")
        if pcm16_16k.size < 4000:
            raise ValueError(f"Public speech is too short: {record.example_id}")
        loaded[record.example_id] = (record, pcm16_16k)
        source_durations.append(pcm16.size / sample_rate)

    by_split: dict[str, list[PublicTrainingRecord]] = {
        "train": [],
        "validation": [],
    }
    for record in records:
        by_split[split_by_source[record.source_group_id]].append(record)
    for split, split_records in by_split.items():
        split_records.sort(
            key=lambda record: hashlib.sha256(
                f"{split_seed}\0{split}\0{record.example_id}".encode("utf-8")
            ).hexdigest()
        )

    output_rows: dict[str, list[dict]] = {"train": [], "validation": []}
    rendered_hashes: set[str] = set()

    def add_rendered_row(
        *,
        split: str,
        example_id: str,
        source_group_id: str,
        source_audio_sha256: str,
        text: str,
        label_origin: str,
        variant: str,
        signal: np.ndarray,
        metadata: dict,
    ) -> None:
        seed = int(
            hashlib.sha256(
                f"{split_seed}\0{source_audio_sha256}\0{variant}".encode("ascii")
            ).hexdigest()[:16],
            16,
        )
        transformed = render_telephony_variant(
            signal,
            source_rate=16000,
            variant=variant,
            noise_seed=seed,
            noise_snr_db=noise_snr_db,
        )
        if transformed.size / 16000.0 > maximum_duration_sec + 1e-6:
            raise ValueError(f"Rendered conversation exceeds 30 seconds: {example_id}")
        safe_group = hashlib.sha256(source_group_id.encode("utf-8")).hexdigest()[:12]
        relative_audio = (
            Path("audio") / split / safe_group / f"{example_id}-{variant}.wav"
        )
        destination = output / relative_audio
        _write_wav(destination, transformed)
        digest = _sha256_file(destination)
        if digest in protected.audio_sha256:
            raise ValueError("Rendered audio matches a protected holdout")
        if digest in rendered_hashes:
            raise ValueError(f"Duplicate rendered audio SHA-256: {digest}")
        rendered_hashes.add(digest)
        output_rows[split].append(
            {
                "schema_version": 1,
                "example_id": f"{example_id}-{variant}",
                "source_example_id": example_id,
                "source_group_id": source_group_id,
                "source_audio_sha256": source_audio_sha256,
                "split": split,
                "variant": variant,
                "audio_file": relative_audio.as_posix(),
                "audio_sha256": digest,
                "sample_rate_hz": 16000,
                "duration_sec": round(transformed.size / 16000.0, 6),
                "text": text,
                "label_origin": label_origin,
                "dataset": dataset,
                "gold_used": False,
                "synthetic_conversation": metadata,
            }
        )

    if include_single_bandlimited:
        for split, split_records in by_split.items():
            for record in split_records:
                _loaded_record, signal = loaded[record.example_id]
                add_rendered_row(
                    split=split,
                    example_id=f"{record.example_id}-single",
                    source_group_id=record.source_group_id,
                    source_audio_sha256=record.audio_sha256,
                    text=record.text,
                    label_origin=record.label_origin,
                    variant="bandlimited",
                    signal=signal,
                    metadata={"mode": "single_replay", "constituent_count": 1},
                )

    conversation_counts = {"train": 0, "validation": 0}
    skipped_pair_counts = {"train": 0, "validation": 0}
    overlap_counts = {"train": 0, "validation": 0}
    for split, split_records in by_split.items():
        variants = (
            train_conversation_variants
            if split == "train"
            else validation_conversation_variants
        )
        for position in range(0, len(split_records) - 1, 2):
            first_record = split_records[position]
            second_record = split_records[position + 1]
            _first_loaded, first_signal = loaded[first_record.example_id]
            _second_loaded, second_signal = loaded[second_record.example_id]
            pair_key = hashlib.sha256(
                f"{split_seed}\0{first_record.example_id}\0{second_record.example_id}".encode(
                    "utf-8"
                )
            ).hexdigest()
            pair_seed = int(pair_key[:16], 16)
            mixed, mix_metadata = _mix_public_conversation(
                first_signal,
                second_signal,
                sample_rate=16000,
                seed=pair_seed,
            )
            if mixed.size / 16000.0 > maximum_duration_sec:
                skipped_pair_counts[split] += 1
                continue
            pair_id = f"conversation-{pair_key[:20]}"
            group_id = (
                "fleurs-conversation:"
                + hashlib.sha256(
                    "\0".join(
                        sorted(
                            (first_record.source_group_id, second_record.source_group_id)
                        )
                    ).encode("utf-8")
                ).hexdigest()[:24]
            )
            source_digest = _canonical_digest(
                sorted((first_record.audio_sha256, second_record.audio_sha256))
            )
            text = f"{first_record.text} {second_record.text}"
            metadata = {
                "mode": "two_speaker_start_order",
                "constituent_count": 2,
                "constituent_example_ids": [
                    first_record.example_id,
                    second_record.example_id,
                ],
                **mix_metadata,
            }
            for variant in variants:
                add_rendered_row(
                    split=split,
                    example_id=pair_id,
                    source_group_id=group_id,
                    source_audio_sha256=source_digest,
                    text=text,
                    label_origin="public_human_reference_synthetic_mix",
                    variant=variant,
                    signal=mixed,
                    metadata=metadata,
                )
            conversation_counts[split] += 1
            overlap_counts[split] += int(bool(mix_metadata["overlap"]))

    for split, rows in output_rows.items():
        _write_jsonl(output / f"{split}.jsonl", rows)
    train_sources = {row["source_group_id"] for row in output_rows["train"]}
    validation_sources = {
        row["source_group_id"] for row in output_rows["validation"]
    }
    leakage = sorted(train_sources & validation_sources)
    if leakage:
        raise AssertionError(
            f"Source-group split leaked: {', '.join(leakage[:10])}"
        )

    input_fingerprint_rows = [
        {
            "audio_sha256": record.audio_sha256,
            "example_id": record.example_id,
            "label_origin": record.label_origin,
            "split": record.split,
            "source_group_id": record.source_group_id,
            "text": record.text,
        }
        for record in sorted(records, key=lambda row: row.example_id)
    ]
    configuration = {
        "strategy": "public_source_independent_telephony_v1",
        "augmentation": "two_speaker_conversation_mix_v1",
        "split_seed": split_seed,
        "split_strategy": split_strategy,
        "train_conversation_variants": list(train_conversation_variants),
        "validation_conversation_variants": list(
            validation_conversation_variants
        ),
        "include_single_bandlimited": include_single_bandlimited,
        "noise_snr_db": noise_snr_db,
        "target_sample_rate_hz": 16000,
        "telephony_bandwidth_hz": 8000,
        "maximum_duration_sec": maximum_duration_sec,
        "transcript_order": "utterance_start_order",
    }
    report = {
        "schema_version": 1,
        "strategy": configuration["strategy"],
        "dataset": dataset,
        "input_manifest": str(Path(input_manifest).resolve()),
        "input_fingerprint_sha256": _canonical_digest(input_fingerprint_rows),
        "configuration": configuration,
        "configuration_fingerprint_sha256": _canonical_digest(configuration),
        "source_record_count": len(records),
        "source_group_count": len({record.source_group_id for record in records}),
        "source_duration_sec": round(sum(source_durations), 6),
        "splits": {
            split: {
                "source_group_count": len(
                    {row["source_group_id"] for row in output_rows[split]}
                ),
                "source_record_count": len(by_split[split]),
                "conversation_count": conversation_counts[split],
                "overlap_conversation_count": overlap_counts[split],
                "skipped_pair_count": skipped_pair_counts[split],
                "rendered_example_count": len(output_rows[split]),
            }
            for split in ("train", "validation")
        },
        "protected_holdouts": {
            "packet_paths": list(protected.packet_paths),
            "protected_source_id_count": len(protected_ids),
            "protected_audio_sha256_count": len(protected.audio_sha256),
            "source_id_overlap": [],
            "audio_sha256_overlap": [],
        },
        "gold_used": False,
        "representative_holdout_contamination": False,
        "production_eligible": False,
        "accuracy_claim": None,
        "next_gate": (
            "Train and freeze a candidate, then measure complete independent "
            "representative Gold before promotion."
        ),
    }
    _write_json(output / "manifest.json", report)
    validate_public_telephony_training_set(output)
    return report
