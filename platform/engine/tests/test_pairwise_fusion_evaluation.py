from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from azcall.pairwise_fusion_evaluation import evaluate_owner_gold_pairwise


def _result(
    source_id: str,
    text: str,
    confidence: float | None = None,
    *,
    configuration_digest: str | None = None,
) -> dict:
    return {
        "source_id": source_id,
        "provider": "test-provider",
        "model": "test-model",
        "configuration_digest": configuration_digest,
        "transcript": {
            "text": text,
            "segments": [
                {
                    "text": text,
                    "words": [
                        {"text": word, "probability": confidence}
                        for word in text.split()
                    ],
                }
            ],
        },
    }


class OwnerGoldPairwiseTests(unittest.TestCase):
    def test_holds_out_complete_original_source_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            first = root / "first"
            second = root / "second"
            gold_root = packet / "gold/owner-reviewed/reviewer-a"
            for path in (first, second, gold_root):
                path.mkdir(parents=True)
            calls = []
            for index, group in enumerate(("group-a", "group-a", "group-b"), 1):
                call_id = f"call_{index:02d}"
                source_id = f"{index:016x}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": group},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(
                        {
                            "source_id": source_id,
                            "segments": [{"text": "salam dünya"}],
                        }
                    ),
                    encoding="utf-8",
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(_result(source_id, "salam dünya", 0.9)),
                    encoding="utf-8",
                )
                (second / f"{call_id}.json").write_text(
                    json.dumps(_result(source_id, "salam dunya")),
                    encoding="utf-8",
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            result = evaluate_owner_gold_pairwise(
                packet=packet, first_dir=first, second_dir=second
            )

            self.assertEqual(result["clip_count"], 3)
            self.assertEqual(result["source_group_count"], 2)
            folds = {
                fold["held_out_source_group"]: fold["held_out_calls"]
                for fold in result["folds"]
            }
            self.assertEqual(folds["group-a"], ["call_01", "call_02"])
            self.assertEqual(folds["group-b"], ["call_03"])
            self.assertEqual(
                result["candidate_identity"]["first"]["providers"],
                ["test-provider"],
            )
            self.assertEqual(
                result["candidate_identity"]["first"]["result_count"], 3
            )
            self.assertEqual(
                len(result["candidate_identity"]["first"]["result_set_sha256"]),
                64,
            )
            self.assertFalse(result["promotion_allowed"])

    def test_candidate_identity_binds_exact_result_and_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            first = root / "first"
            second = root / "second"
            gold_root = packet / "gold/owner-reviewed/reviewer-a"
            for path in (first, second, gold_root):
                path.mkdir(parents=True)
            calls = []
            for index, group in enumerate(("group-a", "group-b"), 1):
                call_id = f"call_{index:02d}"
                source_id = f"{index:016x}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": group},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(
                        {"source_id": source_id, "segments": [{"text": "salam"}]}
                    ),
                    encoding="utf-8",
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(
                        _result(
                            source_id,
                            "salam",
                            configuration_digest="first-config",
                        )
                    ),
                    encoding="utf-8",
                )
                (second / f"{call_id}.json").write_text(
                    json.dumps(
                        _result(
                            source_id,
                            "salam",
                            configuration_digest="second-config",
                        )
                    ),
                    encoding="utf-8",
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            before = evaluate_owner_gold_pairwise(
                packet=packet, first_dir=first, second_dir=second
            )
            changed = _result(
                "0000000000000001",
                "başqa mətn",
                configuration_digest="first-config",
            )
            (first / "call_01.json").write_text(
                json.dumps(changed), encoding="utf-8"
            )
            after = evaluate_owner_gold_pairwise(
                packet=packet, first_dir=first, second_dir=second
            )

        self.assertEqual(
            before["candidate_identity"]["first"]["configuration_digests"],
            ["first-config"],
        )
        self.assertEqual(
            before["candidate_identity"]["second"]["configuration_digests"],
            ["second-config"],
        )
        self.assertTrue(
            before["candidate_identity"]["first"]["configuration_coherent"]
        )
        self.assertEqual(
            before["candidate_identity"]["first"][
                "configuration_digest_coverage"
            ],
            1.0,
        )
        self.assertNotEqual(
            before["candidate_identity"]["first"]["result_set_sha256"],
            after["candidate_identity"]["first"]["result_set_sha256"],
        )

    def test_selected_subset_is_explicitly_operationally_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            first = root / "first"
            second = root / "second"
            gold_root = packet / "gold/owner-reviewed/reviewer-a"
            for path in (first, second, gold_root):
                path.mkdir(parents=True)
            calls = []
            for index, group in enumerate(("group-a", "group-a", "group-b"), 1):
                call_id = f"call_{index:02d}"
                source_id = f"{index:016x}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": group},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(
                        {"source_id": source_id, "segments": [{"text": "salam"}]}
                    ),
                    encoding="utf-8",
                )
                for candidate_root in (first, second):
                    (candidate_root / f"{call_id}.json").write_text(
                        json.dumps(_result(source_id, "salam")), encoding="utf-8"
                    )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            result = evaluate_owner_gold_pairwise(
                packet=packet,
                first_dir=first,
                second_dir=second,
                selected_call_ids={"call_01", "call_03"},
            )

        self.assertEqual(result["clip_count"], 2)
        self.assertEqual(result["expected_clip_count"], 3)
        self.assertFalse(result["operationally_complete"])
        self.assertEqual(result["missing_call_ids"], ["call_02"])
        self.assertIn("operationally incomplete", result["limitations"][-1])

    def test_missing_second_candidate_can_fail_closed_to_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            first = root / "first"
            second = root / "second"
            gold_root = packet / "gold/owner-reviewed/reviewer-a"
            for path in (first, second, gold_root):
                path.mkdir(parents=True)
            calls = []
            for index, group in enumerate(("group-a", "group-b"), 1):
                call_id = f"call_{index:02d}"
                source_id = f"{index:016x}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": group},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(
                        {
                            "source_id": source_id,
                            "segments": [{"text": "saat 10:00 dan"}],
                        }
                    ),
                    encoding="utf-8",
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(_result(source_id, "saat 10:00 dan")),
                    encoding="utf-8",
                )
                if index == 1:
                    (second / f"{call_id}.json").write_text(
                        json.dumps(_result(source_id, "saat 10:00 dan")),
                        encoding="utf-8",
                    )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            result = evaluate_owner_gold_pairwise(
                packet=packet,
                first_dir=first,
                second_dir=second,
                second_fallback_to_first=True,
            )

        self.assertTrue(result["operationally_complete"])
        self.assertFalse(result["second_provider_complete"])
        self.assertEqual(result["second_fallback_call_ids"], ["call_02"])
        self.assertEqual(result["comparison"]["second"]["word_errors"], 0)
        self.assertEqual(
            result["comparison"]["cross_validated_fusion"]["word_errors"], 0
        )
        self.assertEqual(result["cross_validated_vs_first"]["clip_losses"], 0)

    def test_rejects_candidate_source_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            first = root / "first"
            second = root / "second"
            gold_root = packet / "gold/owner-reviewed/reviewer-a"
            for path in (first, second, gold_root):
                path.mkdir(parents=True)
            calls = []
            for index, group in enumerate(("group-a", "group-b"), 1):
                call_id = f"call_{index:02d}"
                source_id = f"{index:016x}"
                calls.append(
                    {
                        "call_id": call_id,
                        "source_id": source_id,
                        "clip_provenance": {"original_source_id": group},
                    }
                )
                (gold_root / f"{call_id}.json").write_text(
                    json.dumps(
                        {"source_id": source_id, "segments": [{"text": "salam"}]}
                    ),
                    encoding="utf-8",
                )
                (first / f"{call_id}.json").write_text(
                    json.dumps(_result("f" * 16, "salam")), encoding="utf-8"
                )
                (second / f"{call_id}.json").write_text(
                    json.dumps(_result(source_id, "salam")), encoding="utf-8"
                )
            (packet / "tasks.json").write_text(
                json.dumps({"calls": calls}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "source_id mismatch"):
                evaluate_owner_gold_pairwise(
                    packet=packet, first_dir=first, second_dir=second
                )
