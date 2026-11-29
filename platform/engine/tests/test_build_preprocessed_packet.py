from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.build_preprocessed_packet import build_preprocessed_packet


def _write_wav(path: Path, *, sample: int) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(sample.to_bytes(2, "little", signed=True) * 8000)


class BuildPreprocessedPacketTests(unittest.TestCase):
    def test_processed_hash_and_reference_provenance_are_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "source"
            processed = root / "processed"
            output = root / "output"
            (source / "audio").mkdir(parents=True)
            processed.mkdir()
            source_audio = source / "audio" / "call_01.wav"
            processed_audio = processed / "call_01.wav"
            _write_wav(source_audio, sample=1)
            _write_wav(processed_audio, sample=2)
            source_digest = hashlib.sha256(source_audio.read_bytes()).hexdigest()
            processed_digest = hashlib.sha256(processed_audio.read_bytes()).hexdigest()
            (source / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source_digest[:16],
                                "audio_file": "audio/call_01.wav",
                                "clip_provenance": {
                                    "original_source_id": "source-group-a"
                                },
                            }
                        ],
                    }
                )
            )

            result = build_preprocessed_packet(
                source_packet=source,
                processed_audio_dir=processed,
                output_packet=output,
                transform="test-transform",
            )

            call = result["calls"][0]
            self.assertEqual(call["source_id"], processed_digest[:16])
            self.assertEqual(
                call["preprocessing_provenance"]["reference_source_id"],
                source_digest[:16],
            )
            self.assertEqual(
                call["preprocessing_provenance"]["processed_audio_sha256"],
                processed_digest,
            )
            self.assertFalse(result["contains_transcript_pii"])
            self.assertEqual(
                call["reference_clip_provenance"]["original_source_id"],
                "source-group-a",
            )
            self.assertTrue((output / call["audio_file"]).is_file())

    def test_source_packet_hash_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "source"
            processed = root / "processed"
            (source / "audio").mkdir(parents=True)
            processed.mkdir()
            _write_wav(source / "audio" / "call_01.wav", sample=1)
            _write_wav(processed / "call_01.wav", sample=2)
            (source / "tasks.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "private": True,
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "0" * 16,
                                "audio_file": "audio/call_01.wav",
                            }
                        ],
                    }
                )
            )

            with self.assertRaisesRegex(ValueError, "hash does not match"):
                build_preprocessed_packet(
                    source_packet=source,
                    processed_audio_dir=processed,
                    output_packet=root / "output",
                    transform="test-transform",
                )


if __name__ == "__main__":
    unittest.main()
