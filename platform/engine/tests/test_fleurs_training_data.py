from __future__ import annotations

import csv
import hashlib
import json
import struct
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from azcall.fleurs_training_data import (
    FLEURS_REVISION,
    FleursFileSpec,
    build_fleurs_training_input,
    extract_fleurs_audio,
)


class FleursTrainingDataTests(unittest.TestCase):
    @staticmethod
    def _wav(path: Path, frequency: float) -> int:
        sample_rate = 16000
        sample_count = 6400
        timeline = np.arange(sample_count) / sample_rate
        signal = np.rint(np.sin(2 * np.pi * frequency * timeline) * 7000).astype(
            "<i2"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(signal.tobytes())
        return sample_count

    @staticmethod
    def _float_wav(path: Path, frequency: float) -> int:
        sample_rate = 16000
        sample_count = 6400
        timeline = np.arange(sample_count) / sample_rate
        payload = np.sin(2 * np.pi * frequency * timeline).astype("<f4").tobytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            b"RIFF"
            + struct.pack("<I", 36 + len(payload))
            + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 3, 1, sample_rate, sample_rate * 4, 4, 32)
            + b"data"
            + struct.pack("<I", len(payload))
        )
        path.write_bytes(header + payload)
        return sample_count

    @staticmethod
    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _fixture(self, root: Path) -> tuple[FleursFileSpec, ...]:
        downloads = root / "downloads"
        downloads.mkdir()
        staging = root / "staging"
        split_data = {
            "train": ("100.wav", "Birinci Azərbaycan cümləsi", 300.0),
            "dev": ("200.wav", "İkinci Azərbaycan cümləsi", 420.0),
        }
        for split, (filename, text, frequency) in split_data.items():
            audio = staging / split / filename
            sample_count = (
                self._wav(audio, frequency)
                if split == "train"
                else self._float_wav(audio, frequency)
            )
            with (downloads / f"{split}.tsv").open(
                "w", encoding="utf-8", newline=""
            ) as output:
                csv.writer(output, delimiter="\t", lineterminator="\n").writerow(
                    [
                        "1" if split == "train" else "2",
                        filename,
                        text,
                        text.casefold(),
                        "letters",
                        str(sample_count),
                        "FEMALE",
                    ]
                )
            with tarfile.open(downloads / f"{split}.tar.gz", "w:gz") as archive:
                archive.add(staging / split, arcname=split)
        return tuple(
            FleursFileSpec(path.name, path.stat().st_size, self._sha(path))
            for path in sorted(downloads.iterdir())
        )

    def test_extracts_verified_archives_and_builds_official_split_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = self._fixture(root)
            extraction = extract_fleurs_audio(
                root / "downloads", root / "source_audio", file_specs=specs
            )
            self.assertEqual(extraction["split_audio_counts"], {"train": 1, "dev": 1})
            report = build_fleurs_training_input(root, file_specs=specs)
            self.assertEqual(report["revision"], FLEURS_REVISION)
            self.assertEqual(report["splits"]["train"]["record_count"], 1)
            self.assertEqual(report["splits"]["validation"]["record_count"], 1)
            self.assertEqual(report["excluded_too_long_count"], 0)
            rows = [
                json.loads(line)
                for line in (root / "input.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual({row["split"] for row in rows}, {"train", "validation"})
            self.assertTrue(all(row["gold_used"] is False for row in rows))

    def test_rejects_path_traversal_archive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = list(self._fixture(root))
            archive_path = root / "downloads" / "dev.tar.gz"
            payload = root / "payload.wav"
            self._wav(payload, 220.0)
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(payload, arcname="../escape.wav")
            specs = [
                FleursFileSpec(spec.relative_path, spec.size, spec.sha256)
                if spec.filename != "dev.tar.gz"
                else FleursFileSpec(
                    spec.relative_path, archive_path.stat().st_size, self._sha(archive_path)
                )
                for spec in specs
            ]
            with self.assertRaisesRegex(ValueError, "Unsafe path"):
                extract_fleurs_audio(
                    root / "downloads", root / "source_audio", file_specs=specs
                )


if __name__ == "__main__":
    unittest.main()
