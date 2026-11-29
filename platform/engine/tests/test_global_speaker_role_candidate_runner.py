from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from azcall.stt_benchmark import file_source_id
from scripts.run_global_speaker_role_candidate import (
    _audit_with_retries,
    _failure_reason,
    _load_source_verified_results,
)


class GlobalSpeakerRoleCandidateRunnerTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path]:
        packet = root / "packet"
        predictions = root / "predictions"
        (packet / "audio").mkdir(parents=True)
        predictions.mkdir()
        audio = packet / "audio" / "call_01.wav"
        audio.write_bytes(b"audio")
        source_id = file_source_id(audio)
        (packet / "tasks.json").write_text(
            json.dumps(
                {
                    "calls": [
                        {
                            "call_id": "call_01",
                            "audio_file": "audio/call_01.wav",
                            "source_id": source_id,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (predictions / "call_01.json").write_text(
            json.dumps({"source_id": source_id}), encoding="utf-8"
        )
        (predictions / "summary.json").write_text(
            json.dumps({"source_id": "not-a-call"}), encoding="utf-8"
        )
        return packet, predictions, audio

    def test_loads_only_manifest_calls_and_ignores_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            packet, predictions, _audio = self._fixture(Path(directory))
            results = _load_source_verified_results(
                packet=packet, predictions=predictions, selected=set()
            )
        self.assertEqual(list(results), ["call_01"])

    def test_rejects_packet_and_prediction_source_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            packet, predictions, audio = self._fixture(Path(directory))
            manifest = json.loads((packet / "tasks.json").read_text())
            manifest["calls"][0]["source_id"] = "wrong"
            (packet / "tasks.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Packet source_id mismatch"):
                _load_source_verified_results(
                    packet=packet, predictions=predictions, selected=set()
                )

            manifest["calls"][0]["source_id"] = file_source_id(audio)
            (packet / "tasks.json").write_text(json.dumps(manifest))
            (predictions / "call_01.json").write_text(
                json.dumps({"source_id": "wrong"})
            )
            with self.assertRaisesRegex(ValueError, "Prediction source_id mismatch"):
                _load_source_verified_results(
                    packet=packet, predictions=predictions, selected=set()
                )

    def test_rejects_unknown_selected_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            packet, predictions, _audio = self._fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "Unknown selected calls"):
                _load_source_verified_results(
                    packet=packet,
                    predictions=predictions,
                    selected={"call_02"},
                )

    def test_retries_transient_url_errors(self) -> None:
        expected = {"assignments": []}
        side_effects = [urllib.error.URLError("temporary"), expected]
        with mock.patch(
            "scripts.run_global_speaker_role_candidate.audit_global_speaker_roles",
            side_effect=side_effects,
        ) as audit, mock.patch(
            "scripts.run_global_speaker_role_candidate.time.sleep"
        ) as sleep:
            result = _audit_with_retries(
                result={"source_id": "source"},
                api_key="secret",
                model="model",
                timeout_sec=10,
                max_attempts=3,
                retry_backoff_sec=0.5,
            )

        self.assertEqual(result["attempt_count"], 2)
        self.assertEqual(audit.call_count, 2)
        sleep.assert_called_once_with(0.5)

    def test_retry_failure_reason_does_not_include_error_detail(self) -> None:
        error = urllib.error.URLError("transcript or credential detail")
        self.assertEqual(_failure_reason(error), "str")


if __name__ == "__main__":
    unittest.main()
