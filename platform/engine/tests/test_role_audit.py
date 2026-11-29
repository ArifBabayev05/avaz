from __future__ import annotations

import unittest
import json
from unittest import mock

from azcall.role_audit import (
    _context_candidates,
    _global_speaker_digest,
    _segment_digest,
    apply_consensus,
    apply_global_speaker_role_consistency,
    apply_global_speaker_role_audit_consensus,
    apply_guarded_speaker_role_propagation,
    audit_global_speaker_roles,
    audit_roles,
)


class RoleAuditTests(unittest.TestCase):
    @staticmethod
    def ambiguous_fixture(*, overlap: bool = False, provider_role: str = "operator"):
        result = {
            "source_id": "source",
            "model": "hybrid",
            "transcript": {
                "segments": [
                    {
                        "role": provider_role,
                        "text": "Zəhmət olmasa gözləyin",
                        "words": [
                            {
                                "role": provider_role,
                                "overlap": overlap,
                                "role_boundary_uncertain": False,
                            }
                        ],
                    }
                ]
            },
            "summary": {},
        }
        digest = _segment_digest(result)
        audits = []
        for model, role in (("a", "operator"), ("b", "operator"), ("c", "customer")):
            audits.append(
                {
                    "source_id": "source",
                    "segment_digest": digest,
                    "model": model,
                    "assignments": [
                        {"index": 0, "role": role, "confidence": 0.92}
                    ],
                }
            )
        return result, audits, digest

    def test_long_audit_is_chunked_with_complete_global_indexes(self) -> None:
        result = {
            "source_id": "source",
            "transcript": {
                "segments": [
                    {"start": index, "end": index + 1, "role": "operator", "text": f"row {index}"}
                    for index in range(74)
                ]
            },
        }
        requests = []

        class Response:
            def __init__(self, payload: dict) -> None:
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self) -> bytes:
                return json.dumps(self.payload).encode("utf-8")

        def urlopen(request, timeout, context):
            self.assertIsNotNone(context)
            payload = json.loads(request.data)
            item = payload["response_format"]["json_schema"]["schema"]["properties"]["assignments"]["items"]
            index_schema = item["properties"]["index"]
            requests.append(payload)
            assignments = [
                {"index": index, "role": "operator", "confidence": 0.95}
                for index in range(index_schema["minimum"], index_schema["maximum"] + 1)
            ]
            return Response(
                {
                    "choices": [
                        {"message": {"content": json.dumps({"assignments": assignments})}}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01},
                }
            )

        with mock.patch("azcall.role_audit.urllib.request.urlopen", side_effect=urlopen):
            audit = audit_roles(result=result, api_key="secret", model="model")

        self.assertEqual(len(requests), 2)
        self.assertEqual([row["index"] for row in audit["assignments"]], list(range(74)))
        self.assertEqual(audit["usage"]["prompt_tokens"], 20)
        self.assertEqual(audit["usage"]["cost"], 0.02)

    def test_applies_only_unanimous_high_confidence_roles(self) -> None:
        result = {
            "source_id": "source",
            "model": "hybrid",
            "transcript": {
                "segments": [
                    {"role": "customer", "text": "Gözləyin", "words": [{"role": "customer"}]},
                    {"role": "operator", "text": "Bəli", "words": [{"role": "operator"}]},
                ]
            },
            "summary": {},
        }
        digest = _segment_digest(result)
        audits = []
        for model, second_role in (("a", "customer"), ("b", "operator"), ("c", "customer")):
            audits.append(
                {
                    "source_id": "source",
                    "segment_digest": digest,
                    "model": model,
                    "assignments": [
                        {"index": 0, "role": "operator", "confidence": 0.95},
                        {"index": 1, "role": second_role, "confidence": 0.95},
                    ],
                }
            )
        output = apply_consensus(result=result, audits=audits)
        self.assertEqual(
            [segment["role"] for segment in output["transcript"]["segments"]],
            ["operator", "unknown"],
        )
        self.assertEqual(output["role_audit"]["corrected_segment_count"], 1)
        self.assertEqual(output["role_audit"]["review_segment_count"], 1)

    def test_two_context_judges_can_apply_supported_role(self) -> None:
        result, audits, digest = self.ambiguous_fixture()
        evidence = _context_candidates(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )
        context_audits = [
            {
                "source_id": "source",
                "segment_digest": digest,
                "model": model,
                "eligible_candidates": evidence,
                "assignments": [
                    {"index": 0, "role": "operator", "confidence": confidence}
                ],
            }
            for model, confidence in (("judge-a", 0.96), ("judge-b", 0.94))
        ]

        output = apply_consensus(
            result=result,
            audits=audits,
            context_audits=context_audits,
        )

        segment = output["transcript"]["segments"][0]
        self.assertEqual(segment["role"], "operator")
        self.assertEqual(segment["role_audit"]["resolution_source"], "guarded_context_resolver")
        self.assertEqual(output["role_audit"]["context_resolved_segment_count"], 1)
        self.assertEqual(output["role_audit"]["review_segment_count"], 0)

    def test_context_judge_disagreement_keeps_unknown(self) -> None:
        result, audits, digest = self.ambiguous_fixture()
        evidence = _context_candidates(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )
        context_audits = [
            {
                "source_id": "source",
                "segment_digest": digest,
                "model": model,
                "eligible_candidates": evidence,
                "assignments": [
                    {"index": 0, "role": role, "confidence": 0.97}
                ],
            }
            for model, role in (("judge-a", "operator"), ("judge-b", "unknown"))
        ]

        output = apply_consensus(
            result=result,
            audits=audits,
            context_audits=context_audits,
        )

        self.assertEqual(output["transcript"]["segments"][0]["role"], "unknown")
        self.assertEqual(output["role_audit"]["context_resolved_segment_count"], 0)
        self.assertEqual(output["role_audit"]["review_segment_count"], 1)

    def test_overlap_is_not_candidate_and_provider_conflict_is_flagged(self) -> None:
        overlap_result, audits, _ = self.ambiguous_fixture(overlap=True)
        conflict_result, conflict_audits, _ = self.ambiguous_fixture(
            provider_role="customer"
        )

        overlap = _context_candidates(
            result=overlap_result,
            audits=audits,
            minimum_confidence=0.8,
        )
        conflict = _context_candidates(
            result=conflict_result,
            audits=conflict_audits,
            minimum_confidence=0.8,
        )

        self.assertEqual(overlap, [])
        self.assertEqual(len(conflict), 1)
        self.assertTrue(conflict[0]["provider_conflict"])

    def test_provider_conflict_requires_stronger_context_confidence(self) -> None:
        result, audits, digest = self.ambiguous_fixture(provider_role="customer")
        evidence = _context_candidates(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )
        context_audits = [
            {
                "source_id": "source",
                "segment_digest": digest,
                "model": model,
                "eligible_candidates": evidence,
                "assignments": [
                    {"index": 0, "role": "operator", "confidence": 0.94}
                ],
            }
            for model in ("judge-a", "judge-b")
        ]

        output = apply_consensus(
            result=result,
            audits=audits,
            context_audits=context_audits,
        )

        self.assertEqual(output["transcript"]["segments"][0]["role"], "unknown")
        self.assertEqual(output["role_audit"]["context_resolved_segment_count"], 0)

    def test_single_context_judge_cannot_override_consensus(self) -> None:
        result, audits, digest = self.ambiguous_fixture()
        evidence = _context_candidates(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )
        context_audit = {
            "source_id": "source",
            "segment_digest": digest,
            "model": "single-judge",
            "eligible_candidates": evidence,
            "assignments": [
                {"index": 0, "role": "operator", "confidence": 0.99}
            ],
        }

        with self.assertRaisesRegex(ValueError, "At least two independent"):
            apply_consensus(
                result=result,
                audits=audits,
                context_audits=[context_audit],
            )

    def test_global_speaker_guard_recovers_low_confidence_four_source_agreement(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "operator",
                            "votes": {"operator": 3},
                        },
                    },
                    {
                        "speaker": "speaker_1",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"customer": 3},
                        },
                    },
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "operator",
                            "votes": {"operator": 3},
                        },
                    },
                ]
            },
            "role_identity": {"role_review_segment_count": 3},
            "role_audit": {
                "model_count": 3,
                "resolved_segment_count": 0,
                "review_segment_count": 3,
            },
            "summary": {},
        }

        output = apply_global_speaker_role_consistency(result)

        self.assertEqual(
            [segment["role"] for segment in output["transcript"]["segments"]],
            ["operator", "customer", "operator"],
        )
        self.assertEqual(
            output["role_mapping"],
            {"speaker_0": "operator", "speaker_1": "customer"},
        )
        self.assertEqual(output["role_audit"]["review_segment_count"], 0)
        self.assertEqual(
            output["role_audit"]["global_speaker_resolved_segment_count"],
            3,
        )

    def test_global_speaker_guard_rejects_provider_or_pair_conflict(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"operator": 3},
                        },
                    },
                    {
                        "speaker": "speaker_1",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"customer": 3},
                        },
                    },
                ]
            },
            "role_audit": {"model_count": 3, "review_segment_count": 2},
        }

        output = apply_global_speaker_role_consistency(result)

        self.assertEqual(
            [segment["role"] for segment in output["transcript"]["segments"]],
            ["unknown", "unknown"],
        )
        self.assertNotIn("role_mapping", output)

    def test_guarded_speaker_propagation_infers_supported_complement(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}, {"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "operator",
                            "votes": {"operator": 2, "customer": 1},
                            "minimum_confidence": 0.74,
                        },
                    },
                    {
                        "speaker": "speaker_1",
                        "role": "customer",
                        "words": [{"role": "customer"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"customer": 3},
                            "minimum_confidence": 0.9,
                        },
                    },
                ]
            },
            "role_mapping": {"speaker_1": "customer"},
            "role_identity": {"verified": False},
            "role_audit": {
                "model_count": 3,
                "resolved_segment_count": 1,
                "review_segment_count": 1,
            },
            "summary": {},
        }

        output = apply_guarded_speaker_role_propagation(result)

        self.assertEqual(output["role_mapping"]["speaker_0"], "operator")
        self.assertEqual(output["transcript"]["segments"][0]["role"], "operator")
        self.assertEqual(
            output["role_audit"]["speaker_role_propagated_word_count"], 2
        )
        self.assertTrue(
            output["role_audit"]["speaker_role_complement_inferred"]
        )

    def test_guarded_speaker_propagation_uses_mapping_without_crossing_conflict(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"customer": 2, "operator": 1},
                            "minimum_confidence": 0.7,
                        },
                    },
                    {
                        "speaker": "speaker_1",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "customer",
                            "votes": {"customer": 3},
                            "minimum_confidence": 0.9,
                        },
                    },
                ]
            },
            "role_mapping": {
                "speaker_0": "customer",
                "speaker_1": "operator",
            },
            "role_identity": {"verified": False},
            "role_audit": {
                "model_count": 3,
                "resolved_segment_count": 0,
                "review_segment_count": 2,
            },
            "summary": {},
        }

        output = apply_guarded_speaker_role_propagation(result)

        self.assertEqual(
            [segment["role"] for segment in output["transcript"]["segments"]],
            ["customer", "unknown"],
        )
        self.assertEqual(
            output["role_audit"]["speaker_role_propagated_segment_count"], 1
        )

    def test_guarded_speaker_propagation_rejects_low_confidence_evidence(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "operator",
                            "votes": {"operator": 3},
                            "minimum_confidence": 0.4,
                        },
                    }
                ]
            },
            "role_mapping": {"speaker_0": "operator"},
            "role_audit": {"model_count": 3, "review_segment_count": 1},
        }

        output = apply_guarded_speaker_role_propagation(result)

        self.assertEqual(output["transcript"]["segments"][0]["role"], "unknown")
        self.assertNotIn("speaker_role_propagation_strategy", output["role_audit"])

    def test_guarded_speaker_propagation_reads_final_ensemble_audit_summary(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "words": [{"role": "unknown"}],
                        "role_audit": {
                            "provider_role": "operator",
                            "votes": {"operator": 3},
                            "minimum_confidence": 0.9,
                        },
                    }
                ]
            },
            "role_mapping": {"speaker_0": "operator"},
            "ensemble": {
                "role_audit": {"model_count": 3, "review_segment_count": 1}
            },
        }

        output = apply_guarded_speaker_role_propagation(result)

        self.assertEqual(output["transcript"]["segments"][0]["role"], "operator")
        self.assertEqual(
            output["ensemble"]["role_audit"][
                "speaker_role_propagated_segment_count"
            ],
            1,
        )

    @staticmethod
    def global_speaker_fixture() -> dict:
        return {
            "source_id": "source",
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "speaker": "speaker_0",
                        "role": "unknown",
                        "text": "Buyurun, sizə necə kömək edim?",
                        "words": [{"role": "unknown"}],
                    },
                    {
                        "start": 1.0,
                        "end": 2.0,
                        "speaker": "speaker_1",
                        "role": "unknown",
                        "text": "Sifarişim barədə məlumat istəyirəm.",
                        "words": [{"role": "unknown"}],
                    },
                ]
            },
            "role_identity": {"verified": False},
            "role_audit": {"review_segment_count": 2},
        }

    def test_global_dialogue_audit_returns_complete_sorted_mapping(self) -> None:
        result = self.global_speaker_fixture()

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "assignments": [
                                                {
                                                    "speaker": "speaker_0",
                                                    "role": "operator",
                                                    "confidence": 0.93,
                                                },
                                                {
                                                    "speaker": "speaker_1",
                                                    "role": "customer",
                                                    "confidence": 0.91,
                                                },
                                            ]
                                        }
                                    )
                                }
                            }
                        ],
                        "usage": {"cost": 0.001},
                    }
                ).encode("utf-8")

        with mock.patch(
            "azcall.role_audit.urllib.request.urlopen",
            return_value=Response(),
        ):
            audit = audit_global_speaker_roles(
                result=result,
                api_key="secret",
                model="judge-a",
            )

        self.assertEqual(
            [row["speaker"] for row in audit["assignments"]],
            ["speaker_0", "speaker_1"],
        )
        self.assertEqual(audit["speaker_digest"], _global_speaker_digest(result))
        self.assertEqual(audit["usage"]["cost"], 0.001)

    def test_global_dialogue_consensus_applies_only_unanimous_pair(self) -> None:
        result = self.global_speaker_fixture()
        digest = _global_speaker_digest(result)
        audits = [
            {
                "source_id": "source",
                "speaker_digest": digest,
                "model": model,
                "assignments": [
                    {
                        "speaker": "speaker_0",
                        "role": "operator",
                        "confidence": 0.9,
                    },
                    {
                        "speaker": "speaker_1",
                        "role": "customer",
                        "confidence": 0.88,
                    },
                ],
            }
            for model in ("judge-a", "judge-b", "judge-c")
        ]

        output = apply_global_speaker_role_audit_consensus(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )

        self.assertEqual(
            output["role_mapping"],
            {"speaker_0": "operator", "speaker_1": "customer"},
        )
        self.assertEqual(
            [segment["role"] for segment in output["transcript"]["segments"]],
            ["operator", "customer"],
        )
        self.assertEqual(output["global_speaker_role_audit"]["status"], "accepted")

        audits[-1] = {
            **audits[-1],
            "assignments": [
                {
                    "speaker": "speaker_0",
                    "role": "customer",
                    "confidence": 0.95,
                },
                {
                    "speaker": "speaker_1",
                    "role": "operator",
                    "confidence": 0.95,
                },
            ],
        }
        rejected = apply_global_speaker_role_audit_consensus(
            result=result,
            audits=audits,
            minimum_confidence=0.8,
        )
        self.assertNotIn("role_mapping", rejected)
        self.assertEqual(
            rejected["global_speaker_role_audit"]["status"],
            "review_required",
        )


if __name__ == "__main__":
    unittest.main()
