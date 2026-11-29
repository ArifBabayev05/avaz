from __future__ import annotations

import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.build_turn_chunk_packet import build_packet, plan_turn_chunks
from scripts.merge_turn_chunk_predictions import merge_predictions


def _wav(path: Path, seconds: float = 2.0) -> None:
    samples = [100, -100] * int(4000 * seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))


class TurnChunkCandidateTests(unittest.TestCase):
    def test_planner_uses_gap_midpoints_and_keeps_overlap_together(self) -> None:
        plans = plan_turn_chunks(
            [
                {"start": 0.1, "end": 0.7, "role": "customer"},
                {"start": 0.6, "end": 1.0, "role": "operator"},
                {"start": 1.4, "end": 1.8, "role": "customer"},
            ],
            duration_sec=2.0,
        )

        self.assertEqual(len(plans), 2)
        self.assertEqual(plans[0]["start_sec"], 0.0)
        self.assertEqual(plans[0]["end_sec"], 1.2)
        self.assertEqual(plans[0]["roles"], ["customer", "operator"])
        self.assertEqual(plans[1]["start_sec"], 1.2)
        self.assertEqual(plans[1]["end_sec"], 2.0)

    def test_packet_and_merge_preserve_original_source_and_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packet = root / "packet"
            anchor = root / "anchor"
            chunks = root / "chunks"
            predictions = root / "predictions"
            merged = root / "merged"
            audio = packet / "audio" / "call_01.wav"
            _wav(audio)
            from scripts.build_turn_chunk_packet import content_id

            source_id = content_id(audio)
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": source_id,
                                "audio_file": "audio/call_01.wav",
                                "audio_duration_sec": 2.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            anchor.mkdir()
            (anchor / "call_01.json").write_text(
                json.dumps(
                    {
                        "source_id": source_id,
                        "transcript": {
                            "segments": [
                                {
                                    "start": 0.1,
                                    "end": 0.7,
                                    "text": "salam",
                                    "role": "operator",
                                },
                                {
                                    "start": 1.3,
                                    "end": 1.8,
                                    "text": "bəli",
                                    "role": "customer",
                                },
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            result = build_packet(
                packet=packet,
                anchor_dir=anchor,
                output=chunks,
                requested_calls={"call_01"},
            )
            self.assertEqual(result["call_count"], 2)

            predictions.mkdir()
            for index, call in enumerate(result["calls"], start=1):
                (predictions / f"{call['call_id']}.json").write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "source_id": call["source_id"],
                            "model": "test/model",
                            "text": "bir" if index == 1 else "iki",
                            "transcript": {
                                "segments": [
                                    {
                                        "start": 0.1,
                                        "end": 0.3,
                                        "text": "bir" if index == 1 else "iki",
                                        "role": "unknown",
                                    }
                                ]
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            summary = merge_predictions(
                packet=packet,
                chunk_packet=chunks,
                predictions=predictions,
                output=merged,
            )
            row = json.loads((merged / "call_01.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["call_count"], 1)
            self.assertEqual(row["source_id"], source_id)
            self.assertEqual(row["transcript"]["text"], "bir iki")
            self.assertEqual(
                [segment["role"] for segment in row["transcript"]["segments"]],
                ["operator", "customer"],
            )
            self.assertGreater(row["transcript"]["segments"][1]["start"], 1.0)


if __name__ == "__main__":
    unittest.main()
