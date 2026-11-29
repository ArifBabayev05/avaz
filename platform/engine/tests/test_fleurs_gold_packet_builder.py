from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
import wave
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_fleurs_gold_packet.py"
SPEC = importlib.util.spec_from_file_location("build_fleurs_gold_packet", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FleursGoldPacketBuilderTests(unittest.TestCase):
    def test_manifest_pins_dataset_revision_and_tsv_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "audio"
            audio.mkdir()
            tsv = root / "test.tsv"
            durations = [5.0] * 6 + [8.0] * 10 + [12.0] * 8
            with tsv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                for index, duration in enumerate(durations, start=1):
                    filename = f"clip-{index}.wav"
                    with wave.open(str(audio / filename), "wb") as output:
                        output.setnchannels(1)
                        output.setsampwidth(2)
                        output.setframerate(16000)
                        output.writeframes(b"\x00\x00" * 1600)
                    writer.writerow(
                        [
                            f"sentence-{index}",
                            filename,
                            f"Mətn {index}",
                            f"mətn {index}",
                            int(duration * 16000),
                            "MALE",
                        ]
                    )

            manifest = MODULE.build_packet(
                tsv=tsv,
                audio_dir=audio,
                output=root / "packet",
                split="test",
            )

            self.assertEqual(manifest["call_count"], 24)
            self.assertEqual(manifest["dataset"], "google/fleurs")
            self.assertEqual(manifest["dataset_revision"], MODULE.FLEURS_REVISION)
            self.assertEqual(
                manifest["source_tsv_sha256"], hashlib.sha256(tsv.read_bytes()).hexdigest()
            )
            self.assertEqual(
                manifest["selection_strategy"],
                "azcall-fleurs-sha256-duration-buckets-v1",
            )
            first_gold = json.loads(
                (root / "packet" / "gold" / "fleurs_01.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(first_gold["source"]["revision"], MODULE.FLEURS_REVISION)


if __name__ == "__main__":
    unittest.main()
