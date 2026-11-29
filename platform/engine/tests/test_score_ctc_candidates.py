from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_ctc_candidates.py"
SPEC = importlib.util.spec_from_file_location("score_ctc_candidates", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ScoreCtcCandidatesTests(unittest.TestCase):
    def test_candidate_text_preserves_segment_boundaries(self) -> None:
        rendered = MODULE._candidate_text(
            {
                "transcript": {
                    "text": "SəsinizHansı",
                    "segments": [{"text": "Səsiniz"}, {"text": "Hansı"}],
                }
            }
        )

        self.assertEqual(rendered, "Səsiniz Hansı")

    def test_maps_contextual_numeric_words_to_protected_evaluation_digits(self) -> None:
        expanded = MODULE._evaluation_token_scores(
            "salam on bir manat",
            ["salam", "on", "bir", "manat"],
            [0.9, 0.8, 0.75, 0.7],
        )

        self.assertEqual(expanded, [0.9, None, None, 0.7])

    def test_resolves_audio_from_selector_union_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_packet = root / "source"
            union_packet = root / "union"
            (source_packet / "audio").mkdir(parents=True)
            union_packet.mkdir()
            audio = source_packet / "audio" / "call.wav"
            audio.write_bytes(b"test-wave-content")
            source_id = hashlib.sha256(audio.read_bytes()).hexdigest()[:16]
            (source_packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {"call_id": "call_01", "audio_file": "audio/call.wav"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            resolved = MODULE._resolve_audio(
                union_packet,
                {
                    "call_id": "rep_call_01",
                    "audio_file": "audio/call.wav",
                    "source_id": source_id,
                    "selector_union_provenance": {
                        "packet": str(source_packet),
                        "source_call_id": "call_01",
                    },
                },
            )

        self.assertEqual(resolved, audio.resolve())

    def test_rejects_provenance_audio_with_wrong_source_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_packet = root / "source"
            union_packet = root / "union"
            (source_packet / "audio").mkdir(parents=True)
            union_packet.mkdir()
            (source_packet / "audio" / "call.wav").write_bytes(b"audio")
            (source_packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {"call_id": "call_01", "audio_file": "audio/call.wav"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                MODULE._resolve_audio(
                    union_packet,
                    {
                        "call_id": "rep_call_01",
                        "audio_file": "audio/call.wav",
                        "source_id": "0" * 16,
                        "selector_union_provenance": {
                            "packet": str(source_packet),
                            "source_call_id": "call_01",
                        },
                    },
                )


if __name__ == "__main__":
    unittest.main()
