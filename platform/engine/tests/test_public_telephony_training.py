from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from azcall.public_telephony_training import (
    build_public_conversation_training_set,
    build_public_telephony_training_set,
    validate_public_telephony_training_set,
)


class PublicTelephonyTrainingTests(unittest.TestCase):
    @staticmethod
    def _wav(path: Path, *, frequency: float, duration: float = 0.4) -> None:
        sample_rate = 16000
        timeline = np.arange(round(sample_rate * duration)) / sample_rate
        samples = np.rint(np.sin(2 * np.pi * frequency * timeline) * 9000).astype(
            "<i2"
        )
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(samples.tobytes())

    @staticmethod
    def _packet(root: Path, *, source_id: str, audio: Path) -> Path:
        packet = root / "protected"
        (packet / "audio").mkdir(parents=True)
        protected_audio = packet / "audio" / "call_01.wav"
        protected_audio.write_bytes(audio.read_bytes())
        (packet / "tasks.json").write_text(
            json.dumps(
                {
                    "calls": [
                        {
                            "call_id": "call_01",
                            "source_id": "clip-source",
                            "audio_file": "audio/call_01.wav",
                            "clip_provenance": {
                                "original_source_id": source_id,
                                "source_start": 0.0,
                                "source_end": 0.4,
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return packet

    @staticmethod
    def _build(manifest: Path, output: Path, packet: Path) -> dict:
        return build_public_telephony_training_set(
            input_manifest=manifest,
            output_dir=output,
            dataset_name="example/azerbaijani",
            dataset_version="revision-1",
            dataset_license="CC-BY-4.0",
            dataset_url="https://example.test/dataset",
            protected_packet_paths=[packet],
            validation_fraction=0.34,
            split_seed=41,
        )

    def test_build_is_deterministic_and_has_no_source_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_source = root / "holdout.wav"
            self._wav(protected_source, frequency=180)
            packet = self._packet(
                root, source_id="private-call-source", audio=protected_source
            )
            lines = []
            for index, group in enumerate(("speaker-a", "speaker-a", "speaker-b", "speaker-c")):
                audio = root / f"public-{index}.wav"
                self._wav(audio, frequency=300 + index * 40)
                lines.append(
                    {
                        "example_id": f"public-{index}",
                        "source_group_id": group,
                        "audio_path": audio.name,
                        "text": f" Azərbaycan dili nümunəsi {index} ",
                        "label_origin": "public_reference",
                    }
                )
            manifest = root / "input.jsonl"
            manifest.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines),
                encoding="utf-8",
            )
            first = self._build(manifest, root / "first", packet)
            second = self._build(manifest, root / "second", packet)

            self.assertEqual(
                first["input_fingerprint_sha256"], second["input_fingerprint_sha256"]
            )
            self.assertEqual(
                first["configuration_fingerprint_sha256"],
                second["configuration_fingerprint_sha256"],
            )
            train = [
                json.loads(line)
                for line in (root / "first" / "train.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            validation = [
                json.loads(line)
                for line in (root / "first" / "validation.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertFalse(
                {row["source_group_id"] for row in train}
                & {row["source_group_id"] for row in validation}
            )
            self.assertEqual({row["variant"] for row in train}, {"bandlimited", "mulaw", "noisy"})
            self.assertEqual({row["variant"] for row in validation}, {"bandlimited"})
            self.assertTrue(all(row["sample_rate_hz"] == 16000 for row in train + validation))
            self.assertFalse(first["gold_used"])
            self.assertFalse(first["representative_holdout_contamination"])
            self.assertIsNone(first["accuracy_claim"])
            validation_report = validate_public_telephony_training_set(root / "first")
            self.assertEqual(validation_report["status"], "valid")
            self.assertEqual(
                validation_report["train_example_count"], len(train)
            )

            first_audio = sorted((root / "first" / "audio").rglob("*.wav"))
            second_audio = sorted((root / "second" / "audio").rglob("*.wav"))
            self.assertEqual(len(first_audio), len(second_audio))
            self.assertEqual(
                [hashlib.sha256(path.read_bytes()).hexdigest() for path in first_audio],
                [hashlib.sha256(path.read_bytes()).hexdigest() for path in second_audio],
            )

    def test_rejects_protected_source_id_before_writing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_audio = root / "holdout.wav"
            public_audio = root / "public.wav"
            second_audio = root / "second.wav"
            self._wav(protected_audio, frequency=180)
            self._wav(public_audio, frequency=360)
            self._wav(second_audio, frequency=420)
            packet = self._packet(
                root, source_id="private-call-source", audio=protected_audio
            )
            manifest = root / "input.jsonl"
            manifest.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "source_group_id": "private-call-source",
                                "audio_path": public_audio.name,
                                "text": "sızma nümunəsi",
                            }
                        ),
                        json.dumps(
                            {
                                "source_group_id": "public-source",
                                "audio_path": second_audio.name,
                                "text": "ictimai nümunə",
                            }
                        ),
                    )
                ),
                encoding="utf-8",
            )
            output = root / "output"
            with self.assertRaisesRegex(ValueError, "contamination.*source IDs"):
                self._build(manifest, output, packet)
            self.assertFalse(output.exists())

    def test_rejects_exact_protected_audio_even_with_new_source_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_audio = root / "holdout.wav"
            second_audio = root / "second.wav"
            self._wav(protected_audio, frequency=180)
            self._wav(second_audio, frequency=440)
            packet = self._packet(
                root, source_id="private-call-source", audio=protected_audio
            )
            manifest = root / "input.jsonl"
            manifest.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "source_group_id": "renamed-private-source",
                                "audio_path": protected_audio.name,
                                "text": "yenidən adlandırılmış sızma",
                            }
                        ),
                        json.dumps(
                            {
                                "source_group_id": "public-source",
                                "audio_path": second_audio.name,
                                "text": "ictimai nümunə",
                            }
                        ),
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "contamination.*audio SHA-256"):
                self._build(manifest, root / "output", packet)

    def test_rejects_owner_gold_label_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.wav"
            second = root / "second.wav"
            protected = root / "holdout.wav"
            self._wav(first, frequency=300)
            self._wav(second, frequency=400)
            self._wav(protected, frequency=180)
            packet = self._packet(root, source_id="private-source", audio=protected)
            manifest = root / "input.jsonl"
            manifest.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "source_group_id": "speaker-a",
                                "audio_path": first.name,
                                "text": "birinci",
                                "label_origin": "owner_gold",
                            }
                        ),
                        json.dumps(
                            {
                                "source_group_id": "speaker-b",
                                "audio_path": second.name,
                                "text": "ikinci",
                            }
                        ),
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Owner Gold is forbidden"):
                self._build(manifest, root / "output", packet)

    def test_validator_rejects_tampered_rendered_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_audio = root / "holdout.wav"
            first = root / "first.wav"
            second = root / "second.wav"
            self._wav(protected_audio, frequency=180)
            self._wav(first, frequency=300)
            self._wav(second, frequency=420)
            packet = self._packet(root, source_id="private-source", audio=protected_audio)
            manifest = root / "input.jsonl"
            manifest.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "source_group_id": "speaker-a",
                                "audio_path": first.name,
                                "text": "birinci nümunə",
                                "split": "train",
                            }
                        ),
                        json.dumps(
                            {
                                "source_group_id": "speaker-b",
                                "audio_path": second.name,
                                "text": "ikinci nümunə",
                                "split": "validation",
                            }
                        ),
                    )
                ),
                encoding="utf-8",
            )
            output = root / "output"
            report = self._build(manifest, output, packet)
            self.assertEqual(
                report["configuration"]["split_strategy"], "explicit_upstream_split"
            )
            rendered = next((output / "audio").rglob("*.wav"))
            rendered.write_bytes(rendered.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_public_telephony_training_set(output)

    def test_builds_deterministic_source_isolated_conversations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected_audio = root / "holdout.wav"
            self._wav(protected_audio, frequency=180)
            packet = self._packet(
                root, source_id="private-source", audio=protected_audio
            )
            rows = []
            for index in range(8):
                audio = root / f"public-{index}.wav"
                self._wav(audio, frequency=280 + index * 35, duration=0.55)
                rows.append(
                    {
                        "example_id": f"public-{index}",
                        "source_group_id": f"recording-{index}",
                        "audio_path": audio.name,
                        "text": f"ictimai cümlə {index}",
                        "label_origin": "public_human_reference",
                        "split": "train" if index < 4 else "validation",
                        "gold_used": False,
                    }
                )
            manifest = root / "input.jsonl"
            manifest.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                ),
                encoding="utf-8",
            )

            def build(output: Path) -> dict:
                return build_public_conversation_training_set(
                    input_manifest=manifest,
                    output_dir=output,
                    dataset_name="example/public-az",
                    dataset_version="revision-1",
                    dataset_license="CC-BY-4.0",
                    dataset_url="https://example.test/public-az",
                    protected_packet_paths=[packet],
                    split_seed=73,
                )

            first = build(root / "first")
            second = build(root / "second")
            self.assertEqual(
                first["configuration_fingerprint_sha256"],
                second["configuration_fingerprint_sha256"],
            )
            self.assertEqual(first["splits"]["train"]["conversation_count"], 2)
            self.assertEqual(
                first["splits"]["validation"]["conversation_count"], 2
            )
            train_rows = [
                json.loads(line)
                for line in (root / "first" / "train.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            validation_rows = [
                json.loads(line)
                for line in (root / "first" / "validation.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(train_rows), 10)
            self.assertEqual(len(validation_rows), 6)
            self.assertEqual(
                {
                    row["variant"]
                    for row in train_rows
                    if row["synthetic_conversation"]["constituent_count"] == 2
                },
                {"bandlimited", "mulaw", "noisy"},
            )
            self.assertFalse(
                {row["source_group_id"] for row in train_rows}
                & {row["source_group_id"] for row in validation_rows}
            )
            self.assertEqual(
                validate_public_telephony_training_set(root / "first")["status"],
                "valid",
            )
            first_hashes = [
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((root / "first" / "audio").rglob("*.wav"))
            ]
            second_hashes = [
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((root / "second" / "audio").rglob("*.wav"))
            ]
            self.assertEqual(first_hashes, second_hashes)


if __name__ == "__main__":
    unittest.main()
