from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.models import AudioProfile
from azcall.packet_audio_audit import (
    audit_packet_audio,
    signal_findings,
    synchronize_prediction_directory,
)


def profile() -> AudioProfile:
    return AudioProfile(
        path="ignored.wav",
        channels=1,
        sample_rate_hz=8000,
        sample_width_bits=16,
        duration_sec=12.0,
        peak_dbfs=-3.0,
        rms_dbfs=-22.0,
        clipped_sample_pct=0.0,
        vad_speech_sec=9.0,
        vad_speech_pct=75.0,
        median_speech_dbfs=-24.0,
        median_nonspeech_dbfs=-45.0,
        level_separation_db=21.0,
        codec="pcm_s16le",
        container="wav",
    )


class FakeInspector:
    def inspect(self, _path: Path) -> AudioProfile:
        return profile()


class PacketAudioAuditTests(unittest.TestCase):
    def test_valid_packet_metadata_passes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "audio").mkdir()
            (root / "predictions" / "model-a").mkdir(parents=True)
            (root / "audio" / "call_01.wav").write_bytes(b"test")
            prediction = {
                "call_id": "call_01",
                "source_id": "source-1",
                "audio": {
                    "path": "packet://call_01",
                    "duration_sec": 12.0,
                    "vad_speech_sec": 9.0,
                },
            }
            (root / "predictions" / "model-a" / "call_01.json").write_text(
                json.dumps(prediction), encoding="utf-8"
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source-1",
                                "audio_file": "audio/call_01.wav",
                                "prediction_files": {
                                    "model-a": "predictions/model-a/call_01.json"
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report = audit_packet_audio(root, inspector=FakeInspector())

            self.assertEqual(report["signal_gate_passed_count"], 1)
            self.assertEqual(report["prediction_metadata_consistent_count"], 1)
            self.assertEqual(
                report["speech_density_tier_counts"],
                {"medium_speech_density": 1},
            )

    def test_invalid_clipped_metadata_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "audio").mkdir()
            (root / "predictions" / "model-a").mkdir(parents=True)
            (root / "audio" / "call_01.wav").write_bytes(b"test")
            (root / "predictions" / "model-a" / "call_01.json").write_text(
                json.dumps(
                    {
                        "call_id": "wrong",
                        "source_id": "wrong",
                        "audio": {
                            "path": "old.wav",
                            "duration_sec": 100.0,
                            "vad_speech_sec": 120.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source-1",
                                "audio_file": "audio/call_01.wav",
                                "prediction_files": {
                                    "model-a": "predictions/model-a/call_01.json"
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report = audit_packet_audio(root, inspector=FakeInspector())

            self.assertEqual(report["prediction_metadata_consistent_count"], 0)
            self.assertEqual(report["metadata_finding_counts"]["DURATION_MISMATCH"], 1)
            self.assertEqual(report["metadata_finding_counts"]["INVALID_VAD_DURATION"], 1)

    def test_signal_gate_uses_existing_quality_thresholds(self) -> None:
        low = profile()
        low.peak_dbfs = -40.0
        low.vad_speech_sec = 0.5
        self.assertEqual(
            signal_findings(low), ["TOO_LITTLE_SPEECH", "VERY_LOW_LEVEL"]
        )

    def test_synchronizes_audio_metadata_and_clamps_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packet = root / "packet"
            predictions = root / "external"
            (packet / "audio").mkdir(parents=True)
            predictions.mkdir()
            (packet / "audio" / "call_01.wav").write_bytes(b"test")
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "source-1",
                                "audio_file": "audio/call_01.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (predictions / "call_01.json").write_text(
                json.dumps(
                    {
                        "source_id": "source-1",
                        "audio": {"duration_sec": 100.0, "vad_speech_sec": 90.0},
                        "transcript": {
                            "segments": [
                                {
                                    "start": 11.8,
                                    "end": 12.1,
                                    "words": [
                                        {"text": "xanım", "start": 11.8, "end": 12.1}
                                    ],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = synchronize_prediction_directory(
                packet, predictions, inspector=FakeInspector()
            )
            repaired = json.loads(
                (predictions / "call_01.json").read_text(encoding="utf-8")
            )

            self.assertEqual(report["timing_clamped_count"], 1)
            self.assertEqual(repaired["audio"]["duration_sec"], 12.0)
            self.assertEqual(repaired["audio"]["vad_speech_sec"], 9.0)
            self.assertEqual(
                repaired["transcript"]["segments"][0]["words"][0]["end"],
                12.0,
            )


if __name__ == "__main__":
    unittest.main()
