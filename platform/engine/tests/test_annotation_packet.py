from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

from azcall.annotation_packet import (
    _clip_prediction,
    create_annotation_packet,
    create_representative_annotation_packet,
    create_targeted_annotation_packet,
    load_prediction_sets,
    safe_model_name,
)
from azcall.review_server import build_gold, safe_annotator_id


def prediction(source: str, audio_path: Path, mapping: dict[str, str]) -> dict:
    return {
        "source_id": source,
        "audio": {"path": str(audio_path), "duration_sec": 2.0},
        "role_mapping": mapping,
        "role_confidence": 0.95,
        "diarization": {
            "turns": [
                {"start": 0.0, "end": 0.8, "speaker": 0},
                {"start": 1.0, "end": 1.8, "speaker": 1},
            ]
        },
        "transcript": {
            "segments": [
                {"start": 0.0, "end": 0.8, "text": "Salam", "words": []},
                {"start": 1.0, "end": 1.8, "text": "Buyurun", "words": []},
            ]
        },
    }


def mark_verified(result: dict) -> dict:
    result["selected_pass"] = "primary"
    result["attempts"] = [{"name": "primary", "role_source": "pbx_channel"}]
    return result


def timed_prediction(
    source: str,
    audio_path: Path,
    mapping: dict[str, str],
    final_word: str,
) -> dict:
    result = prediction(source, audio_path, mapping)
    result["audio"]["duration_sec"] = 4.0
    result["transcript"]["segments"] = [
        {
            "start": 0.5,
            "end": 1.6,
            "text": f"salam {final_word}",
            "words": [
                {
                    "start": 0.5,
                    "end": 0.9,
                    "text": "salam",
                    "role": "operator",
                    "speaker": 0,
                },
                {
                    "start": 1.2,
                    "end": 1.6,
                    "text": final_word,
                    "role": "customer",
                    "speaker": 1,
                },
            ],
        }
    ]
    return result


def write_silent_wav(path: Path, duration_sec: int = 4, sample_rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * duration_sec * sample_rate)


class AnnotationPacketTests(unittest.TestCase):
    def test_clip_ignores_semantic_role_aliases_and_null_diarization(self) -> None:
        item = timed_prediction(
            "a" * 16,
            Path("source.wav"),
            {"agent": "operator", "customer": "customer"},
            "beş",
        )
        item["diarization"] = None

        clipped = _clip_prediction(
            item,
            start=0.0,
            end=2.0,
            source_id="b" * 16,
            call_id="call_01",
        )

        self.assertEqual(clipped["role_mapping"], {})
        self.assertEqual(clipped["diarization"]["turns"], [])
        self.assertEqual(
            clipped["clip_provenance"]["ignored_non_speaker_role_mapping_keys"],
            ["agent", "customer"],
        )

    def test_packet_copies_pseudonymous_audio_and_keeps_private_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "person-phone.wav"
            audio.write_bytes(b"RIFF-private-test")
            source = "a" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name in ("fast", "domain"):
                directory = root / name
                directory.mkdir()
                (directory / "call_01.json").write_text(
                    json.dumps(prediction(source, audio, mapping)), encoding="utf-8"
                )
                entries.append((name, directory))
            output = root / "packet"
            manifest = create_annotation_packet(entries, output)
            self.assertTrue(manifest["private"])
            self.assertEqual(manifest["calls"][0]["audio_file"], "audio/call_01.wav")
            self.assertNotIn("person-phone", (output / "tasks.json").read_text())
            self.assertEqual((output / "audio" / "call_01.wav").read_bytes(), audio.read_bytes())
            private_prediction = json.loads(
                (output / "predictions" / "fast" / "call_01.json").read_text()
            )
            self.assertEqual(private_prediction["audio"]["path"], "packet://call_01")
            self.assertNotIn("_packet_call_name", private_prediction)

    def test_model_name_cannot_escape_packet_directory(self) -> None:
        self.assertEqual(safe_model_name("az-domain_v1"), "az-domain_v1")
        with self.assertRaisesRegex(ValueError, "Model name"):
            safe_model_name("../outside")

    def test_unverified_roles_fail_closed_in_dashboard_packet(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "call.wav"
            audio.write_bytes(b"audio")
            source = "1" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name in ("a", "b"):
                directory = root / name
                directory.mkdir()
                item = timed_prediction(source, audio, mapping, "salam")
                item["selected_pass"] = "primary"
                item["attempts"] = [
                    {"name": "primary", "role_source": "lexical"}
                ]
                (directory / "call_01.json").write_text(
                    json.dumps(item), encoding="utf-8"
                )
                entries.append((name, directory))
            manifest = create_annotation_packet(entries, root / "packet")
        call = manifest["calls"][0]
        self.assertFalse(call["role_identity"]["verified"])
        self.assertEqual(
            {row["suggested_role"] for row in call["review_rows"]}, {"unknown"}
        )
        self.assertEqual(
            {segment["role"] for segment in call["candidates"]["a"]},
            {"speaker_0", "speaker_1"},
        )

    def test_verified_channel_roles_remain_visible(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "call.wav"
            audio.write_bytes(b"audio")
            source = "2" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name in ("a", "b"):
                directory = root / name
                directory.mkdir()
                item = mark_verified(timed_prediction(source, audio, mapping, "salam"))
                (directory / "call_01.json").write_text(
                    json.dumps(item), encoding="utf-8"
                )
                entries.append((name, directory))
            manifest = create_annotation_packet(entries, root / "packet")
        call = manifest["calls"][0]
        self.assertTrue(call["role_identity"]["verified"])
        self.assertEqual(
            {row["suggested_role"] for row in call["review_rows"]},
            {"operator", "customer"},
        )

    def test_prediction_sets_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            audio = root / "a.wav"
            audio.write_bytes(b"x")
            mapping = {"0": "operator", "1": "customer"}
            (first / "call_01.json").write_text(
                json.dumps(prediction("b" * 16, audio, mapping)), encoding="utf-8"
            )
            (second / "call_01.json").write_text(
                json.dumps(prediction("c" * 16, audio, mapping)), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_prediction_sets([("a", first), ("b", second)])

    def test_prediction_loader_ignores_call_named_audit_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "a.wav"
            audio.write_bytes(b"x")
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name in ("a", "b"):
                directory = root / name
                directory.mkdir()
                (directory / "call_01.json").write_text(
                    json.dumps(prediction("b" * 16, audio, mapping)),
                    encoding="utf-8",
                )
                (directory / "call_01-consensus.json").write_text(
                    json.dumps({"decision": "review_required"}),
                    encoding="utf-8",
                )
                entries.append((name, directory))

            names, grouped = load_prediction_sets(entries)

            self.assertEqual(names, ["a", "b"])
            self.assertEqual(set(grouped["a"]), {"b" * 16})

    def test_review_save_builds_valid_draft_gold(self) -> None:
        call = {"source_id": "d" * 16}
        gold = build_gold(
            call,
            {
                "annotator": "reviewer-a",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "role": "operator",
                        "text": "Salam",
                        "overlap": False,
                        "unintelligible": False,
                    }
                ],
            },
        )
        self.assertEqual(gold["review_status"], "draft")
        self.assertEqual(gold["segments"][0]["role"], "operator")
        self.assertEqual(gold["annotation_guideline_version"], 2)
        self.assertEqual(
            gold["annotation_provenance"]["workflow"], "blind_text_and_role_v2"
        )
        self.assertTrue(gold["annotation_provenance"]["presegmented_timestamps"])
        self.assertFalse(
            gold["annotation_provenance"]["model_candidates_revealed"]
        )

    def test_annotator_id_is_safe_for_separate_draft_directories(self) -> None:
        self.assertEqual(safe_annotator_id("reviewer-b_2"), "reviewer-b_2")
        with self.assertRaisesRegex(ValueError, "Annotator ID"):
            safe_annotator_id("../reviewer")

    def test_targeted_packet_writes_valid_retimed_audio_clip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "source.wav"
            write_silent_wav(audio)
            source = "e" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name, final_word in (("fast", "beş"), ("domain", "altı")):
                directory = root / name
                directory.mkdir()
                (directory / "call_01.json").write_text(
                    json.dumps(timed_prediction(source, audio, mapping, final_word)),
                    encoding="utf-8",
                )
                entries.append((name, directory))

            output = root / "targeted"
            manifest = create_targeted_annotation_packet(
                entries,
                output,
                clip_count=1,
                context_sec=0.25,
                minimum_clip_sec=2.0,
            )

            call = manifest["calls"][0]
            self.assertTrue(manifest["targeted"])
            self.assertEqual(manifest["call_count"], 1)
            self.assertNotEqual(call["source_id"], source)
            with wave.open(str(output / call["audio_file"]), "rb") as clipped_audio:
                duration = clipped_audio.getnframes() / clipped_audio.getframerate()
            self.assertAlmostEqual(duration, call["audio_duration_sec"], places=3)
            self.assertLess(duration, 4.0)

            clipped = json.loads(
                (output / call["prediction_files"]["fast"]).read_text(encoding="utf-8")
            )
            self.assertEqual(clipped["call_id"], "call_01")
            self.assertEqual(clipped["source_id"], call["source_id"])
            self.assertEqual(clipped["audio"]["path"], "packet://call_01")
            self.assertAlmostEqual(
                clipped["audio"]["duration_sec"], duration, places=3
            )
            self.assertLessEqual(
                clipped["audio"]["vad_speech_sec"],
                clipped["audio"]["duration_sec"],
            )
            for segment in clipped["transcript"]["segments"]:
                self.assertGreaterEqual(segment["start"], 0.0)
                self.assertLessEqual(segment["end"], duration)
            self.assertEqual(
                clipped["transcript"]["text"],
                " ".join(
                    segment["text"] for segment in clipped["transcript"]["segments"]
                ),
            )
            self.assertGreaterEqual(call["priority_regions"][0]["start"], 0.0)
            self.assertLessEqual(call["priority_regions"][0]["end"], duration)

    def test_representative_packet_uses_speech_time_and_excludes_old_gold(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "source.wav"
            write_silent_wav(audio)
            source = "9" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name, final_word in (("fast", "beş"), ("domain", "altı")):
                directory = root / name
                directory.mkdir()
                item = timed_prediction(source, audio, mapping, final_word)
                item["diarization"]["turns"] = [
                    {"start": 0.0, "end": 1.8, "speaker": 0},
                    {"start": 2.0, "end": 4.0, "speaker": 1},
                ]
                (directory / "call_01.json").write_text(
                    json.dumps(item), encoding="utf-8"
                )
                entries.append((name, directory))

            excluded = root / "old-packet"
            excluded.mkdir()
            (excluded / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "clip_provenance": {
                                    "original_source_id": source,
                                    "source_start": 0.0,
                                    "source_end": 2.0,
                                }
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            manifest = create_representative_annotation_packet(
                entries,
                root / "representative",
                clip_count=1,
                clip_duration_sec=2.0,
                minimum_speech_ratio=0.5,
                exclude_packet_dirs=[excluded],
            )

            call = manifest["calls"][0]
            self.assertTrue(manifest["representative"])
            self.assertEqual(
                manifest["selection"]["strategy"], "representative_speech_time_v1"
            )
            self.assertFalse(manifest["selection"]["selection_uses_stt_text"])
            self.assertEqual(call["clip_provenance"]["source_start"], 2.0)
            self.assertEqual(call["clip_provenance"]["source_end"], 4.0)
            self.assertEqual(
                call["priority_regions"][0]["selection_basis"],
                "diarized_speech_time_only",
            )

    def test_representative_packet_allows_one_anchor_and_fails_role_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "source.wav"
            write_silent_wav(audio)
            directory = root / "production"
            directory.mkdir()
            item = timed_prediction(
                "8" * 16,
                audio,
                {"0": "operator", "1": "customer"},
                "beş",
            )
            item["diarization"]["turns"] = [
                {"start": 0.0, "end": 1.8, "speaker": "speaker_0"},
                {"start": 2.0, "end": 4.0, "speaker": "speaker_1"},
            ]
            item["role_mapping"] = {
                "speaker_0": "operator",
                "speaker_1": "customer",
            }
            (directory / "call_01.json").write_text(
                json.dumps(item), encoding="utf-8"
            )

            manifest = create_representative_annotation_packet(
                [("production", directory)],
                root / "representative",
                clip_count=1,
                clip_duration_sec=2.0,
                minimum_speech_ratio=0.5,
            )

            report = manifest["calls"][0]["role_consensus"]
            self.assertEqual(report["decision"], "review_required")
            self.assertEqual(report["metrics"]["model_count"], 1)
            self.assertIn(
                "INSUFFICIENT_ROLE_MODEL_AGREEMENT", report["reasons"]
            )
            clipped = json.loads(
                (
                    root
                    / "representative"
                    / "predictions"
                    / "production"
                    / "call_01.json"
                ).read_text()
            )
            self.assertEqual(clipped["role_mapping"]["0"], "operator")
            self.assertEqual(clipped["diarization"]["turns"][0]["speaker"], 0)

    def test_representative_packet_can_exclude_entire_original_sources(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            directory = root / "production"
            directory.mkdir()
            for index in (1, 2):
                audio = root / f"source-{index}.wav"
                write_silent_wav(audio)
                item = timed_prediction(
                    str(index) * 16,
                    audio,
                    {"0": "operator", "1": "customer"},
                    "beş",
                )
                item["diarization"]["turns"] = [
                    {"start": 0.0, "end": 4.0, "speaker": 0}
                ]
                (directory / f"call_{index:02d}.json").write_text(
                    json.dumps(item), encoding="utf-8"
                )

            excluded = root / "old-packet"
            excluded.mkdir()
            (excluded / "tasks.json").write_text(
                json.dumps(
                    {
                        "calls": [
                            {
                                "clip_provenance": {
                                    "original_source_id": "1" * 16,
                                    "source_start": 0.0,
                                    "source_end": 1.0,
                                }
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            manifest = create_representative_annotation_packet(
                [("production", directory)],
                root / "representative",
                clip_count=1,
                clip_duration_sec=2.0,
                minimum_speech_ratio=0.5,
                exclude_source_packet_dirs=[excluded],
            )

            self.assertEqual(
                manifest["calls"][0]["clip_provenance"]["original_source_id"],
                "2" * 16,
            )
            self.assertEqual(
                manifest["selection"]["excluded_original_source_count"], 1
            )
            self.assertEqual(
                manifest["selection"]["excluded_available_source_count"], 1
            )
            self.assertEqual(
                manifest["selection"]["eligible_original_source_count"], 1
            )

    def test_targeted_packet_rejects_unavailable_clip_count(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / "source.wav"
            write_silent_wav(audio)
            source = "f" * 16
            mapping = {"0": "operator", "1": "customer"}
            entries = []
            for name, final_word in (("fast", "beş"), ("domain", "altı")):
                directory = root / name
                directory.mkdir()
                (directory / "call_01.json").write_text(
                    json.dumps(timed_prediction(source, audio, mapping, final_word)),
                    encoding="utf-8",
                )
                entries.append((name, directory))

            with self.assertRaisesRegex(ValueError, "Only 1 eligible"):
                create_targeted_annotation_packet(
                    entries,
                    root / "targeted",
                    clip_count=2,
                    max_clips_per_call=2,
                )


if __name__ == "__main__":
    unittest.main()
