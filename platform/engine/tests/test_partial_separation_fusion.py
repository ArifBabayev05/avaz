from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "fuse_partial_separation_predictions.py"
SPEC = importlib.util.spec_from_file_location("fuse_partial_separation_predictions", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PartialSeparationFusionTests(unittest.TestCase):
    def test_add_secondary_is_noop_safe_without_gold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            base = {
                "transcript": {
                    "segments": [
                        {
                            "start": 1.0,
                            "end": 1.0,
                            "words": [
                                {
                                    "start": 1.0,
                                    "end": 1.0,
                                    "text": "Salam",
                                    "speaker": 0,
                                    "role": "speaker_0",
                                }
                            ],
                        }
                    ]
                },
                "diarization": {"turns": [], "overlap_intervals": []},
            }
            separated = {
                "transcript": {"segments": []},
                "embedding_stitch": {
                    "eligible": True,
                    "oracle_role_assignment": False,
                },
            }
            overlap = {"diarization": {"overlap_intervals": []}}
            paths = {
                "base": root / "base.json",
                "separated": root / "separated.json",
                "overlap": root / "overlap.json",
                "output": root / "output.json",
            }
            for name, payload in (
                ("base", base),
                ("separated", separated),
                ("overlap", overlap),
            ):
                paths[name].write_text(json.dumps(payload), encoding="utf-8")

            result = MODULE.fuse(
                base_path=paths["base"],
                separated_path=paths["separated"],
                gold_path=None,
                output=paths["output"],
                padding=0.0,
                oracle_base_roles=False,
                overlap_source_path=paths["overlap"],
                preserve_separated_speaker=True,
                strategy="add_secondary",
            )

            words = [
                word
                for segment in result["transcript"]["segments"]
                for word in segment["words"]
            ]
            self.assertEqual([word["text"] for word in words], ["Salam"])
            self.assertEqual(
                result["partial_separation_fusion"]["base_word_count"], 1
            )
            self.assertEqual(
                result["partial_separation_fusion"]["separated_word_count"], 0
            )
            self.assertFalse(
                result["partial_separation_fusion"][
                    "oracle_source_role_assignment"
                ]
            )


if __name__ == "__main__":
    unittest.main()
