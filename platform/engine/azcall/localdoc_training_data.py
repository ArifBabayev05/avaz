from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import wave
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode

import httpx


DATASET_ID = "LocalDoc/azerbaijani_asr"
DATASET_REVISION = "a1b9796a0ebf66c71f9acf0e85abbd87cc2bd0d7"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_SIZE = 345_643
ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
_SOURCE_FILE = re.compile(r"^(?P<source>[A-Za-z0-9.-]+)_(?P<part>[0-9]+)\.wav$")


def evenly_spaced_offsets(
    *, dataset_size: int, bucket_count: int, rows_per_bucket: int
) -> list[int]:
    if dataset_size <= 0 or bucket_count <= 0 or rows_per_bucket <= 0:
        raise ValueError("Dataset and bucket sizes must be positive")
    if rows_per_bucket > dataset_size:
        raise ValueError("rows_per_bucket exceeds the dataset size")
    maximum = dataset_size - rows_per_bucket
    if bucket_count == 1:
        return [maximum // 2]
    offsets = [round(index * maximum / (bucket_count - 1)) for index in range(bucket_count)]
    if len(set(offsets)) != len(offsets):
        raise ValueError("Bucket configuration produces duplicate offsets")
    return offsets


def source_group_id(audio_file: str) -> str:
    filename = Path(str(audio_file)).name
    match = _SOURCE_FILE.fullmatch(filename)
    if match is None:
        raise ValueError(f"Unexpected LocalDoc audio filename: {audio_file}")
    return f"localdoc-source-{match.group('source')}"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _clean_text(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def _get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    attempts: int = 10,
) -> httpx.Response:
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response
        except (httpx.HTTPError, httpx.TimeoutException) as error:
            last_error = error
            if attempt == attempts:
                break
            retry_after = 0.0
            if isinstance(error, httpx.HTTPStatusError):
                raw_retry_after = error.response.headers.get("retry-after", "")
                try:
                    retry_after = float(raw_retry_after)
                except ValueError:
                    retry_after = 0.0
                if error.response.status_code == 429 and retry_after <= 0.0:
                    retry_after = 20.0
            time.sleep(
                max(retry_after, min(20.0, 0.5 * (2 ** (attempt - 1))))
            )
    assert last_error is not None
    raise last_error


def _asset_url(row: dict) -> str:
    assets = row.get("audio")
    if not isinstance(assets, list) or len(assets) != 1:
        raise ValueError("LocalDoc row must expose exactly one audio asset")
    asset = assets[0]
    if not isinstance(asset, dict) or asset.get("type") != "audio/wav":
        raise ValueError("LocalDoc row audio asset must be WAV")
    url = str(asset.get("src") or "")
    revision_marker = f"/{DATASET_REVISION}/"
    if not url.startswith("https://datasets-server.huggingface.co/"):
        raise ValueError("LocalDoc audio asset uses an unexpected host")
    if revision_marker not in url:
        raise ValueError("LocalDoc audio asset does not match the pinned revision")
    return url


def _validate_wav(payload: bytes, *, expected_duration: float) -> dict[str, int | float]:
    import io

    with wave.open(io.BytesIO(payload), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frame_count = audio.getnframes()
    if channels != 1 or sample_width != 2 or sample_rate != 16_000 or frame_count <= 0:
        raise ValueError("LocalDoc asset is not non-empty 16 kHz mono PCM16 WAV")
    duration = frame_count / sample_rate
    if abs(duration - expected_duration) > 0.03:
        raise ValueError(
            f"LocalDoc asset duration mismatch: {duration:.3f}s != {expected_duration:.3f}s"
        )
    return {
        "sample_rate_hz": sample_rate,
        "frame_count": frame_count,
        "duration_sec": round(duration, 6),
    }


def fetch_source_sample(
    *,
    output_dir: str | Path,
    bucket_count: int = 96,
    rows_per_bucket: int = 16,
    dataset_size: int = DATASET_SIZE,
    resume: bool = False,
    page_delay_sec: float = 2.0,
) -> dict:
    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f"Output directory must be empty: {output}")
        unexpected = sorted(
            child.name
            for child in output.iterdir()
            if child.name not in {"audio", "pages"}
        )
        if unexpected:
            raise FileExistsError(
                "Resume directory contains finalized or unexpected files: "
                + ", ".join(unexpected)
            )
    output.mkdir(parents=True, exist_ok=True)
    audio_root = output / "audio"
    audio_root.mkdir(exist_ok=resume)
    pages_root = output / "pages"
    pages_root.mkdir(exist_ok=resume)
    if page_delay_sec < 0.0:
        raise ValueError("page_delay_sec cannot be negative")
    offsets = evenly_spaced_offsets(
        dataset_size=dataset_size,
        bucket_count=bucket_count,
        rows_per_bucket=rows_per_bucket,
    )
    records: list[dict] = []
    seen_rows: set[int] = set()
    source_groups: set[str] = set()
    total_duration = 0.0
    with httpx.Client(follow_redirects=True, timeout=90.0) as client:
        for bucket_index, offset in enumerate(offsets, start=1):
            query = urlencode(
                {
                    "dataset": DATASET_ID,
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": rows_per_bucket,
                }
            )
            page_path = pages_root / f"bucket-{bucket_index:03d}-offset-{offset}.json"
            if page_path.is_file():
                page = json.loads(page_path.read_text(encoding="utf-8"))
            else:
                response = _get_with_retry(client, f"{ROWS_ENDPOINT}?{query}")
                page = response.json()
                _write_json(page_path, page)
                if page_delay_sec:
                    time.sleep(page_delay_sec)
            page_rows = page.get("rows")
            if not isinstance(page_rows, list) or len(page_rows) != rows_per_bucket:
                raise ValueError(f"Unexpected LocalDoc row count at offset {offset}")
            for wrapped in page_rows:
                row_index = int(wrapped["row_idx"])
                if row_index in seen_rows:
                    raise ValueError(f"Duplicate LocalDoc row index: {row_index}")
                row = wrapped.get("row")
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid LocalDoc row: {row_index}")
                text = _clean_text(row.get("text"))
                audio_file = Path(str(row.get("audio_file") or "")).name
                duration = float(row.get("duration") or 0.0)
                if not text or duration <= 0.0:
                    raise ValueError(f"Incomplete LocalDoc row: {row_index}")
                group = source_group_id(audio_file)
                relative_audio = Path("audio") / group / f"row-{row_index}-{audio_file}"
                destination = output / relative_audio
                if destination.is_file():
                    payload = destination.read_bytes()
                else:
                    asset = _get_with_retry(client, _asset_url(row))
                    payload = asset.content
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(payload)
                wav = _validate_wav(payload, expected_duration=duration)
                records.append(
                    {
                        "example_id": f"localdoc-row-{row_index}",
                        "source_group_id": group,
                        "audio_path": relative_audio.as_posix(),
                        "audio_sha256": _sha256_bytes(payload),
                        "text": text,
                        "label_origin": "localdoc_cc_by_4_reference",
                        "dataset_row_index": row_index,
                        "source_audio_file": audio_file,
                        "duration_sec": wav["duration_sec"],
                        "gold_used": False,
                    }
                )
                seen_rows.add(row_index)
                source_groups.add(group)
                total_duration += float(wav["duration_sec"])
            print(
                f"bucket={bucket_index}/{len(offsets)} rows={len(records)} "
                f"groups={len(source_groups)}",
                flush=True,
            )
    records.sort(key=lambda row: int(row["dataset_row_index"]))
    manifest_path = output / "input.jsonl"
    _write_jsonl(manifest_path, records)
    report = {
        "schema_version": 1,
        "status": "source_sample_ready",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "url": f"https://huggingface.co/datasets/{DATASET_ID}",
            "total_record_count": dataset_size,
        },
        "sampling": {
            "strategy": "evenly_spaced_contiguous_buckets_v1",
            "bucket_count": bucket_count,
            "rows_per_bucket": rows_per_bucket,
            "offsets": offsets,
        },
        "sample_record_count": len(records),
        "derived_source_group_count": len(source_groups),
        "sample_duration_sec": round(total_duration, 6),
        "sample_duration_hours": round(total_duration / 3600.0, 6),
        "source_group_derivation": "audio_file prefix before the final numeric segment",
        "speaker_identity_available": False,
        "speaker_independent_validation_claim": False,
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": _sha256_file(manifest_path),
        "gold_used": False,
        "representative_holdout_contamination": False,
        "production_eligible": False,
        "license_note": (
            "CC-BY-4.0 attribution is required; a passing model still needs the "
            "normal production promotion and provenance review gates."
        ),
    }
    _write_json(output / "provenance.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch a revision-pinned, source-grouped LocalDoc ASR pilot sample"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bucket-count", type=int, default=96)
    parser.add_argument("--rows-per-bucket", type=int, default=16)
    parser.add_argument("--dataset-size", type=int, default=DATASET_SIZE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--page-delay-sec", type=float, default=2.0)
    args = parser.parse_args()
    report = fetch_source_sample(
        output_dir=args.output_dir,
        bucket_count=args.bucket_count,
        rows_per_bucket=args.rows_per_bucket,
        dataset_size=args.dataset_size,
        resume=args.resume,
        page_delay_sec=args.page_delay_sec,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
