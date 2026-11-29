from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from azcall.hybrid_stt import (
    add_result_to_review_packet,
    exclude_system_segments,
    fuse_chunked_results,
    fuse_results,
    fuse_role_aware_results,
    merge_local_diarization,
    merge_verified_local_roles,
    map_provider_speaker_roles,
    normalize_result_word_timings,
)


class HybridSttTests(unittest.TestCase):
    def test_aligns_overlapping_chunks_locally_without_duplicate_boundary(self) -> None:
        chunked = {
            "source_id": "same",
            "model": "chunk-model",
            "transcript": {
                "text": "alpha beta gamma delta edge shared next tail",
                "segments": [],
            },
            "chunking": {
                "chunks": [
                    {
                        "index": 0,
                        "position": 0,
                        "status": "merged",
                        "start_sec": 0.0,
                        "end_sec": 6.0,
                        "input_word_count": 6,
                        "dropped_prefix_word_count": 0,
                    },
                    {
                        "index": 1,
                        "position": 1,
                        "status": "merged",
                        "start_sec": 4.0,
                        "end_sec": 10.0,
                        "input_word_count": 4,
                        "dropped_prefix_word_count": 2,
                    },
                ]
            },
        }
        words = []
        for index, text in enumerate(
            "alpha beta gamma delta edge shared next tail".split()
        ):
            words.append(
                {
                    "text": text,
                    "start": index + 0.1,
                    "end": index + 0.4,
                    "speaker": "agent" if index < 4 else "customer",
                    "role": "operator" if index < 4 else "customer",
                }
            )
        timing = {
            "source_id": "same",
            "model": "timing-model",
            "role_identity": {"provider_native_labels_returned": True},
            "transcript": {"segments": [{"words": words}]},
        }

        result = fuse_chunked_results(
            chunked_text_result=chunked, timing_result=timing
        )
        emitted = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual([word["text"] for word in emitted], [word["text"] for word in words])
        self.assertEqual(sum(word["text"] == "shared" for word in emitted), 1)
        self.assertEqual(result["alignment"]["completed_chunk_count"], 2)
        self.assertEqual(result["alignment"]["strategy"], "chunk_local_timing_core_v1")

    def test_fuses_text_words_with_provider_native_roles(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "openai/gpt-transcribe",
            "transcript": {"text": "Salam, hesab 055."},
        }
        role_result = {
            "source_id": "same",
            "model": "scribe_v2",
            "role_identity": {
                "verified": False,
                "provider_native_labels_returned": True,
            },
            "role_mapping": {"agent": "operator", "customer": "customer"},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.0,
                                "end": 0.3,
                                "speaker": "agent",
                                "role": "operator",
                            },
                            {
                                "text": "hesab",
                                "start": 0.4,
                                "end": 0.7,
                                "speaker": "customer",
                                "role": "customer",
                            },
                            {
                                "text": "nol",
                                "start": 0.8,
                                "end": 0.9,
                                "speaker": "customer",
                                "role": "customer",
                            },
                            {
                                "text": "əlli",
                                "start": 0.9,
                                "end": 1.0,
                                "speaker": "customer",
                                "role": "customer",
                            },
                            {
                                "text": "beş",
                                "start": 1.0,
                                "end": 1.1,
                                "speaker": "customer",
                                "role": "customer",
                            },
                        ]
                    }
                ]
            },
        }
        result = fuse_results(text_result=text_result, role_result=role_result)
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual([word["text"] for word in words], ["Salam", "hesab", "055"])
        self.assertEqual([word["text_token_index"] for word in words], [0, 1, 2])
        self.assertEqual([word["role"] for word in words], ["operator", "customer", "customer"])
        self.assertEqual(words[-1]["alignment"], "exact_token")
        self.assertFalse(result["role_identity"]["verified"])
        self.assertEqual(result["alignment"]["exact_token_count"], 3)

    def test_rejects_mismatched_audio(self) -> None:
        with self.assertRaisesRegex(ValueError, "different audio"):
            fuse_results(
                text_result={"source_id": "left"},
                role_result={"source_id": "right"},
            )

    def test_keeps_provider_probability_only_for_exact_fused_words(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "text-model",
            "transcript": {"text": "Salam məbləğ"},
        }
        role_result = {
            "source_id": "same",
            "model": "timing-model",
            "capabilities": {"word_timestamps_returned": True},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.0,
                                "end": 0.2,
                                "probability": 0.96,
                            },
                            {
                                "text": "ünvan",
                                "start": 0.3,
                                "end": 0.6,
                                "probability": 0.72,
                            },
                        ]
                    }
                ]
            },
        }

        result = fuse_results(
            text_result=text_result,
            role_result=role_result,
            allow_unmapped_timing=True,
        )
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual(words[0]["probability"], 0.96)
        self.assertEqual(
            words[0]["probability_source"], "timing_provider_exact_token"
        )
        self.assertIsNone(words[1]["probability"])
        self.assertEqual(words[1]["timing_probability"], 0.72)

    def test_marks_multilingual_ivr_phrases_as_system(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "text-model",
            "transcript": {
                "text": (
                    "Sağ olun Lütfən xətdə gözləyin "
                    "Пожалуйста подождите"
                )
            },
        }
        role_words = []
        start = 0.0
        for text in text_result["transcript"]["text"].split():
            role_words.append(
                {
                    "text": text,
                    "start": start,
                    "end": start + 0.2,
                    "speaker": "customer",
                    "role": "customer",
                }
            )
            start += 0.2
        role_result = {
            "source_id": "same",
            "model": "role-model",
            "role_identity": {"provider_native_labels_returned": True},
            "transcript": {"segments": [{"words": role_words}]},
        }
        result = fuse_results(text_result=text_result, role_result=role_result)
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual([word["role"] for word in words[:2]], ["customer", "customer"])
        self.assertEqual([word["role"] for word in words[2:]], ["system"] * 5)
        self.assertEqual(result["summary"]["role_word_counts"]["system"], 5)
        self.assertTrue(result["role_identity"]["system_prompt_lexicon_applied"])

    def test_excludes_system_segments_but_keeps_audit_copy(self) -> None:
        result = {
            "transcript": {
                "text": "Salam Lütfən gözləyin",
                "segments": [
                    {"role": "operator", "text": "Salam", "words": [{"role": "operator", "text": "Salam"}]},
                    {"role": "system", "text": "Lütfən gözləyin", "words": [{"role": "system", "role_source": "system_prompt_lexicon", "text": "Lütfən"}, {"role": "system", "text": "gözləyin"}]},
                ],
            },
            "summary": {},
        }

        filtered = exclude_system_segments(result)

        self.assertEqual(filtered["transcript"]["text"], "Salam")
        self.assertEqual(len(filtered["transcript"]["ignored_system_segments"]), 1)
        self.assertEqual(filtered["summary"]["ignored_system_word_count"], 2)

    def test_does_not_exclude_llm_only_system_classification(self) -> None:
        result = {
            "transcript": {
                "text": "Səhv rol",
                "segments": [{
                    "role": "system",
                    "text": "Səhv rol",
                    "words": [
                        {"role": "system", "role_source": "word_level_role_aware_alignment", "text": "Səhv"},
                        {"role": "system", "role_source": "word_level_role_aware_alignment", "text": "rol"},
                    ],
                }],
            },
            "summary": {},
        }

        filtered = exclude_system_segments(result)

        self.assertEqual(filtered["transcript"]["text"], "Səhv rol")
        self.assertEqual(filtered["summary"]["ignored_system_word_count"], 0)

    def test_word_level_role_mapping_preserves_system_role(self) -> None:
        role_aware = {
            "source_id": "same",
            "model": "role-model",
            "transcript": {
                "segments": [{"role": "system", "text": "Lütfən xətdə gözləyin"}]
            },
        }
        provider = {
            "source_id": "same",
            "model": "provider-model",
            "transcript": {
                "text": "Lütfən xətdə gözləyin",
                "segments": [{
                    "words": [
                        {"text": "Lütfən", "start": 0.0, "end": 0.2, "speaker": "1", "role": "unknown"},
                        {"text": "xətdə", "start": 0.2, "end": 0.4, "speaker": "1", "role": "unknown"},
                        {"text": "gözləyin", "start": 0.4, "end": 0.7, "speaker": "1", "role": "unknown"},
                    ]
                }],
            },
            "summary": {},
        }

        mapped = map_provider_speaker_roles(
            role_aware_result=role_aware,
            provider_result=provider,
            use_word_level_roles=True,
        )

        self.assertEqual(
            [word["role"] for segment in mapped["transcript"]["segments"] for word in segment["words"]],
            ["system", "system", "system"],
        )

    def test_word_level_role_mapping_rejects_unverified_system_role(self) -> None:
        role_aware = {
            "source_id": "same",
            "model": "role-model",
            "transcript": {
                "segments": [
                    {"role": "customer", "text": "Samsung"},
                    {
                        "role": "system",
                        "text": "Samsungla bağlı yaxınlaşa bilərsiniz həftə içi beş gün",
                    },
                ]
            },
        }
        provider = {
            "source_id": "same",
            "model": "provider-model",
            "transcript": {
                "text": "Samsung Samsungla bağlı yaxınlaşa bilərsiniz həftə içi beş gün",
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Samsung",
                                "start": 0.0,
                                "end": 0.2,
                                "speaker": "1",
                                "role": "unknown",
                            },
                            *[
                                {
                                    "text": text,
                                    "start": 0.2 + index * 0.2,
                                    "end": 0.4 + index * 0.2,
                                    "speaker": "2",
                                    "role": "unknown",
                                }
                                for index, text in enumerate(
                                    "Samsungla bağlı yaxınlaşa bilərsiniz həftə içi beş gün".split()
                                )
                            ],
                        ]
                    }
                ],
            },
            "summary": {},
        }

        mapped = map_provider_speaker_roles(
            role_aware_result=role_aware,
            provider_result=provider,
            use_word_level_roles=True,
        )
        words = [
            word
            for segment in mapped["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual(mapped["role_mapping"], {"1": "customer", "2": "operator"})
        self.assertEqual([word["role"] for word in words], ["customer"] + ["operator"] * 8)
        self.assertFalse(mapped["role_identity"]["system_prompt_lexicon_applied"])

    def test_fails_closed_for_word_inserted_at_role_boundary(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "text-model",
            "transcript": {"text": "Salam yeni hesab"},
        }
        role_result = {
            "source_id": "same",
            "model": "role-model",
            "role_identity": {"provider_native_labels_returned": True},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.0,
                                "end": 0.2,
                                "speaker": "agent",
                                "role": "operator",
                            },
                            {
                                "text": "hesab",
                                "start": 0.4,
                                "end": 0.6,
                                "speaker": "customer",
                                "role": "customer",
                            },
                        ]
                    }
                ]
            },
        }
        result = fuse_results(text_result=text_result, role_result=role_result)
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual([word["role"] for word in words], ["operator", "unknown", "customer"])
        self.assertEqual([word["text_token_index"] for word in words], [0, 1, 2])
        self.assertTrue(words[1]["role_boundary_uncertain"])

    def test_long_single_word_insertion_becomes_separate_uncertain_turn(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "text-model",
            "transcript": {"text": "Salam Bəli davam"},
        }
        role_result = {
            "source_id": "same",
            "model": "role-model",
            "role_identity": {"provider_native_labels_returned": True},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.0,
                                "end": 0.2,
                                "speaker": "agent",
                                "role": "operator",
                            },
                            {
                                "text": "davam",
                                "start": 1.4,
                                "end": 1.7,
                                "speaker": "agent",
                                "role": "operator",
                            },
                        ]
                    }
                ]
            },
        }

        result = fuse_results(text_result=text_result, role_result=role_result)
        segments = result["transcript"]["segments"]
        words = [word for segment in segments for word in segment["words"]]

        self.assertEqual(
            [word["role"] for word in words],
            ["operator", "unknown", "operator"],
        )
        self.assertEqual(len(segments), 3)
        self.assertTrue(words[1]["role_boundary_uncertain"])
        self.assertEqual(words[1]["role_boundary_reason"], "long_inserted_gap")

    def test_trailing_insert_is_clamped_to_audio_duration(self) -> None:
        text_result = {
            "source_id": "same",
            "model": "text-model",
            "transcript": {"text": "Salam xanım"},
        }
        role_result = {
            "source_id": "same",
            "model": "role-model",
            "audio": {"duration_sec": 1.0},
            "role_identity": {"provider_native_labels_returned": True},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.8,
                                "end": 0.98,
                                "speaker": "agent",
                                "role": "operator",
                            }
                        ]
                    }
                ]
            },
        }

        result = fuse_results(text_result=text_result, role_result=role_result)
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual(words[-1]["text"], "xanım")
        self.assertEqual(words[-1]["end"], 1.0)
        self.assertTrue(words[-1]["timing_clamped_to_audio"])
        self.assertEqual(result["alignment"]["timing_clamped_to_audio_count"], 1)

    def test_normalizes_same_speaker_word_timing_overlap(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "words": [
                            {
                                "start": 0.0,
                                "end": 1.0,
                                "speaker": "agent",
                                "role": "operator",
                                "overlap": False,
                            },
                            {
                                "start": 0.5,
                                "end": 1.5,
                                "speaker": "agent",
                                "role": "operator",
                                "overlap": False,
                            },
                        ],
                    }
                ]
            },
            "ensemble": {"alignment": {}},
        }

        count = normalize_result_word_timings(result)
        words = result["transcript"]["segments"][0]["words"]

        self.assertEqual(count, 1)
        self.assertEqual(words[0]["end"], 0.75)
        self.assertEqual(words[1]["start"], 0.75)
        self.assertTrue(words[0]["timing_overlap_normalized"])
        self.assertEqual(
            result["ensemble"]["alignment"]["timing_overlap_normalized_count"],
            1,
        )

    def test_preserves_real_overlap_and_role_boundaries(self) -> None:
        words = [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker": "agent",
                "role": "operator",
                "overlap": True,
            },
            {
                "start": 0.5,
                "end": 1.5,
                "speaker": "customer",
                "role": "customer",
                "overlap": True,
            },
        ]
        result = {
            "transcript": {"segments": [{"start": 0.0, "end": 1.5, "words": words}]},
            "ensemble": {"alignment": {}},
        }

        self.assertEqual(normalize_result_word_timings(result), 0)
        self.assertEqual(words[0]["end"], 1.0)
        self.assertEqual(words[1]["start"], 0.5)

    def test_normalizes_reversed_sequential_word_timings(self) -> None:
        words = [
            {
                "start": 1.0,
                "end": 1.4,
                "speaker": "agent",
                "role": "operator",
                "overlap": False,
            },
            {
                "start": 0.8,
                "end": 1.4,
                "speaker": "agent",
                "role": "operator",
                "overlap": False,
            },
        ]
        result = {
            "transcript": {"segments": [{"start": 0.8, "end": 1.4, "words": words}]},
            "alignment": {},
        }

        self.assertEqual(normalize_result_word_timings(result), 1)
        self.assertEqual(words[1]["start"], 1.4)
        self.assertEqual(words[1]["end"], 1.4)

    def test_merges_local_overlap_and_infers_local_speaker_roles(self) -> None:
        result = {
            "role_mapping": {"agent": "operator", "customer": "customer"},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "start": 0.1,
                                "end": 0.5,
                                "text": "Salam",
                                "role": "operator",
                                "overlap": False,
                            },
                            {
                                "start": 1.5,
                                "end": 1.9,
                                "text": "Bəli",
                                "role": "customer",
                                "overlap": False,
                            },
                        ]
                    }
                ]
            },
        }
        local = {
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 1.0, "speaker": 1},
                    {"start": 1.0, "end": 2.0, "speaker": 0},
                ],
                "overlap_intervals": [[0.3, 0.6]],
            }
        }

        merged = merge_local_diarization(result, local)

        self.assertEqual(merged["role_mapping"]["1"], "operator")
        self.assertEqual(merged["role_mapping"]["0"], "customer")
        self.assertTrue(merged["transcript"]["segments"][0]["words"][0]["overlap"])
        self.assertEqual(
            merged["local_diarization_transfer"]["overlap_word_count"], 1
        )
        self.assertNotIn("diarization", result)

    def test_verified_local_roles_override_cloud_role_guesses(self) -> None:
        result = {
            "role_mapping": {"cloud": "operator"},
            "role_identity": {"verified": False, "source": "cloud"},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "start": 0.1,
                                "end": 0.4,
                                "text": "Salam",
                                "speaker": "cloud",
                                "role": "operator",
                            },
                            {
                                "start": 1.1,
                                "end": 1.4,
                                "text": "Bəli",
                                "speaker": "cloud",
                                "role": "operator",
                            },
                        ]
                    }
                ]
            },
        }
        local = {
            "selected_pass": "primary",
            "attempts": [{"name": "primary", "role_source": "pbx_channel"}],
            "role_mapping": {0: "operator", 1: "customer"},
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 0.8, "speaker": 0},
                    {"start": 0.9, "end": 1.8, "speaker": 1},
                ]
            },
            "transcript": {"segments": []},
        }

        merged = merge_verified_local_roles(result, local)
        words = [
            word
            for segment in merged["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual([word["role"] for word in words], ["operator", "customer"])
        self.assertEqual(merged["role_identity"]["source"], "pbx_channel")
        self.assertTrue(merged["role_identity"]["verified"])
        self.assertEqual(
            merged["verified_local_role_transfer"]["word_coverage"], 1.0
        )

    def test_verified_local_roles_leave_ambiguous_overlap_unknown(self) -> None:
        result = {
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "start": 0.2,
                                "end": 0.5,
                                "text": "Naməlum",
                                "role": "operator",
                            }
                        ]
                    }
                ]
            }
        }
        local = {
            "selected_pass": "primary",
            "attempts": [
                {"name": "primary", "role_source": "operator_voiceprint"}
            ],
            "role_mapping": {0: "operator", 1: "customer"},
            "diarization": {
                "turns": [
                    {"start": 0.0, "end": 0.8, "speaker": 0},
                    {"start": 0.0, "end": 0.8, "speaker": 1},
                ]
            },
            "transcript": {"segments": []},
        }

        merged = merge_verified_local_roles(result, local)
        word = merged["transcript"]["segments"][0]["words"][0]

        self.assertEqual(word["role"], "unknown")
        self.assertTrue(word["role_boundary_uncertain"])
        self.assertEqual(
            merged["verified_local_role_transfer"]["unresolved_word_count"], 1
        )

    def test_unverified_local_roles_do_not_modify_cloud_roles(self) -> None:
        result = {"transcript": {"segments": []}, "marker": "same"}
        local = {
            "selected_pass": "primary",
            "attempts": [{"name": "primary", "role_source": "lexical"}],
        }

        self.assertIs(merge_verified_local_roles(result, local), result)

    def test_role_aware_roles_override_timing_provider_roles(self) -> None:
        role_aware = {
            "source_id": "same",
            "model": "gemini-role-aware",
            "transcript": {
                "segments": [
                    {"role": "operator", "text": "Salam", "overlap": True},
                    {"role": "customer", "text": "Bəli", "overlap": True},
                ]
            },
        }
        timing = {
            "source_id": "same",
            "model": "scribe_v2",
            "role_identity": {
                "verified": False,
                "provider_native_labels_returned": True,
            },
            "role_mapping": {"agent": "operator"},
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.1,
                                "end": 0.4,
                                "speaker": "agent",
                                "role": "operator",
                            },
                            {
                                "text": "Bəli",
                                "start": 0.5,
                                "end": 0.8,
                                "speaker": "agent",
                                "role": "operator",
                            },
                        ]
                    }
                ]
            },
        }

        result = fuse_role_aware_results(
            role_aware_result=role_aware, timing_result=timing
        )
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual([word["role"] for word in words], ["operator", "customer"])
        self.assertEqual([word["start"] for word in words], [0.1, 0.5])
        self.assertTrue(all(word["overlap"] for word in words))

    def test_role_aware_roles_accept_unmapped_timing_provider(self) -> None:
        role_aware = {
            "source_id": "same",
            "model": "gemini-role-aware",
            "transcript": {
                "segments": [
                    {"role": "operator", "text": "Salam"},
                    {"role": "customer", "text": "Bəli"},
                ]
            },
        }
        timing = {
            "source_id": "same",
            "model": "soniox-v5",
            "capabilities": {"word_timestamps_returned": True},
            "role_identity": {
                "provider_native_labels_returned": False,
                "requires_role_mapping": True,
            },
            "transcript": {
                "segments": [
                    {
                        "words": [
                            {
                                "text": "Salam",
                                "start": 0.1,
                                "end": 0.4,
                                "speaker": "1",
                                "role": "unknown",
                            },
                            {
                                "text": "Bəli",
                                "start": 0.5,
                                "end": 0.8,
                                "speaker": "2",
                                "role": "unknown",
                            },
                        ]
                    }
                ]
            },
        }

        result = fuse_role_aware_results(
            role_aware_result=role_aware, timing_result=timing
        )
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]

        self.assertEqual([word["role"] for word in words], ["operator", "customer"])
        self.assertEqual([word["start"] for word in words], [0.1, 0.5])

    def test_maps_provider_speaker_ids_without_replacing_provider_text(self) -> None:
        role_aware = {
            "source_id": "same",
            "model": "role-model",
            "transcript": {
                "segments": [
                    {"role": "operator", "text": "Salam buyurun"},
                    {"role": "customer", "text": "Bəli gözləyirəm"},
                ]
            },
        }
        provider = {
            "source_id": "same",
            "model": "provider-model",
            "transcript": {
                "text": "Salam buyurun Bəli gözləyirəm",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 0.8,
                        "speaker": "1",
                        "words": [
                            {"text": "Salam", "start": 0.0, "end": 0.3, "speaker": "1", "role": "unknown", "overlap": False},
                            {"text": "buyurun", "start": 0.3, "end": 0.8, "speaker": "1", "role": "unknown", "overlap": False},
                        ],
                    },
                    {
                        "start": 0.9,
                        "end": 1.5,
                        "speaker": "2",
                        "words": [
                            {"text": "Bəli", "start": 0.9, "end": 1.1, "speaker": "2", "role": "unknown", "overlap": False},
                            {"text": "gözləyirəm", "start": 1.1, "end": 1.5, "speaker": "2", "role": "unknown", "overlap": False},
                        ],
                    },
                ],
            },
            "summary": {},
        }

        result = map_provider_speaker_roles(
            role_aware_result=role_aware, provider_result=provider
        )

        self.assertEqual(result["role_mapping"], {"1": "operator", "2": "customer"})
        self.assertEqual(result["transcript"]["text"], provider["transcript"]["text"])
        self.assertEqual(
            [
                word["role"]
                for segment in result["transcript"]["segments"]
                for word in segment["words"]
            ],
            ["operator", "operator", "customer", "customer"],
        )

    def test_review_export_includes_ensemble_audit_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            packet.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(
                    {
                        "model_names": [],
                        "calls": [
                            {
                                "call_id": "call_01",
                                "source_id": "same",
                                "candidates": {},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result_path = root / "hybrid.json"
            result_path.write_text(
                json.dumps(
                    {
                        "provider": "hybrid",
                        "source_id": "same",
                        "transcript": {
                            "segments": [
                                {
                                    "start": 0,
                                    "end": 1,
                                    "role": "operator",
                                    "text": "Salam",
                                }
                            ]
                        },
                        "role_identity": {"verified": False},
                        "selection": {
                            "primary_model": "model-a",
                            "selected_models": ["model-a", "model-b"],
                            "excluded_models": ["model-c"],
                        },
                        "adjudication_summary": {
                            "applied_change_count": 2,
                            "review_region_count": 3,
                        },
                        "alignment": {"sequence_match_ratio": 0.8},
                        "summary": {"accuracy_status": "awaiting_human_reference"},
                    }
                ),
                encoding="utf-8",
            )
            add_result_to_review_packet(
                result_path=result_path,
                packet_dir=packet,
                call_id="call_01",
                label="ensemble",
            )
            manifest = json.loads(
                (packet / "tasks.json").read_text(encoding="utf-8")
            )
        metadata = manifest["calls"][0]["candidate_metadata"]["ensemble"]
        self.assertEqual(metadata["primary_model"], "model-a")
        self.assertEqual(metadata["review_region_count"], 3)
        self.assertEqual(metadata["excluded_models"], ["model-c"])


if __name__ == "__main__":
    unittest.main()
