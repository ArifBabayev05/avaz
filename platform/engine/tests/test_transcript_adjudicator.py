from __future__ import annotations

import json
import unittest
import urllib.error
from unittest import mock

from azcall.transcript_adjudicator import (
    apply_decisions,
    build_consensus_decisions,
    build_disagreement_regions,
    build_payload,
    request_decisions,
)


def candidate(model: str, text: str, source_id: str = "same") -> dict:
    return {
        "source_id": source_id,
        "model": model,
        "transcript": {"text": text},
    }


class TranscriptAdjudicatorTests(unittest.TestCase):
    def test_request_uses_certifi_context_and_retries_transient_network_error(self) -> None:
        lattice = build_disagreement_regions(
            [candidate("primary", "salam A50"), candidate("second", "salam A57")]
        )
        decision = {
            "decisions": [
                {
                    "region_id": lattice["regions"][0]["region_id"],
                    "variant_index": None,
                    "confidence": 0.0,
                    "reason_code": "uncertain",
                    "rationale": "Insufficient evidence.",
                }
            ]
        }
        response_body = {
            "choices": [{"message": {"content": json.dumps(decision)}}]
        }

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(response_body).encode()

        calls = []

        def urlopen(_request, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise urllib.error.URLError("temporary")
            return Response()

        with mock.patch(
            "azcall.transcript_adjudicator.urllib.request.urlopen",
            side_effect=urlopen,
        ):
            _body, decisions, _elapsed = request_decisions(
                lattice=lattice,
                model="test/model",
                api_key="secret",
                max_attempts=2,
                retry_delay_sec=0,
            )
        self.assertEqual(decisions, decision)
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(calls[-1]["context"])

    def test_builds_supported_variants_with_context(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "Salam Samsung A50 üçün ödəniş edin"),
                candidate("second", "Salam Samsung A57 üçün ödəniş edin"),
                candidate("third", "Salam Samsung A57 üçün ödəniş edin"),
            ],
            context_words=2,
        )
        self.assertEqual(lattice["source_id"], "same")
        self.assertEqual(len(lattice["regions"]), 1)
        region = lattice["regions"][0]
        self.assertEqual(region["context_before"], "Salam Samsung")
        self.assertEqual(region["context_after"], "üçün ödəniş")
        self.assertTrue(region["contains_digits"])
        self.assertEqual(region["variants"][0]["text"], "A50")
        self.assertEqual(region["variants"][1]["text"], "A57")
        self.assertEqual(region["variants"][1]["support_count"], 2)
        self.assertEqual(region["variants"][1]["support_family_count"], 2)
        self.assertEqual(region["variants"][1]["minimum_token_support"], 2)
        self.assertEqual(region["variants"][1]["minimum_position_support"], 2)

    def test_applies_high_confidence_consensus_variant(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "Samsung A50 modelidir"),
                candidate("second", "Samsung A57 modelidir"),
                candidate("third", "Samsung A57 modelidir"),
            ]
        )
        region_id = lattice["regions"][0]["region_id"]
        tokens, audit = apply_decisions(
            lattice=lattice,
            decisions={
                "decisions": [
                    {
                        "region_id": region_id,
                        "variant_index": 1,
                        "confidence": 0.94,
                        "reason_code": "entity_consensus",
                        "rationale": "Two independent candidates agree.",
                    }
                ]
            },
        )
        self.assertEqual(" ".join(tokens), "Samsung A57 modelidir")
        self.assertEqual(audit[0]["status"], "applied")

    def test_keeps_primary_for_single_model_number_change(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "nömrə 055 601"),
                candidate("second", "nömrə 051 601"),
                candidate("third", "nömrə 055 601"),
            ]
        )
        region_id = lattice["regions"][0]["region_id"]
        tokens, audit = apply_decisions(
            lattice=lattice,
            decisions={
                "decisions": [
                    {
                        "region_id": region_id,
                        "variant_index": 1,
                        "confidence": 0.99,
                        "reason_code": "context",
                        "rationale": "Text-only guess.",
                    }
                ]
            },
        )
        self.assertEqual(" ".join(tokens), "nömrə 055 601")
        self.assertEqual(
            audit[0]["reason"], "critical_entity_requires_two_models"
        )

    def test_entity_consensus_can_combine_independently_supported_tokens(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "Xumar xanım Nayim"),
                candidate("second", "Xumar xanım Naim"),
                candidate("third", "Qumar xanım Naim"),
            ]
        )
        region = lattice["regions"][0]
        chosen = next(
            variant for variant in region["variants"] if variant["text"] == "Xumar xanım Naim"
        )
        self.assertEqual(chosen["support_count"], 1)
        self.assertEqual(chosen["minimum_token_support"], 2)
        self.assertEqual(chosen["minimum_position_support"], 2)
        tokens, audit = apply_decisions(
            lattice=lattice,
            decisions={
                "decisions": [
                    {
                        "region_id": region["region_id"],
                        "variant_index": chosen["index"],
                        "confidence": 0.9,
                        "reason_code": "entity_consensus",
                        "rationale": "Each selected token has independent support.",
                    }
                ]
            },
        )
        self.assertEqual(" ".join(tokens), "Xumar xanım Naim")
        self.assertEqual(audit[0]["status"], "applied")

    def test_rejects_cross_audio_candidates(self) -> None:
        with self.assertRaisesRegex(ValueError, "same audio"):
            build_disagreement_regions(
                [candidate("a", "salam", "one"), candidate("b", "salam", "two")]
            )

    def test_payload_requires_index_only_structured_output(self) -> None:
        lattice = build_disagreement_regions(
            [candidate("a", "salam A50"), candidate("b", "salam A57")]
        )
        payload = build_payload(lattice=lattice, model="test/model")
        self.assertEqual(payload["model"], "test/model")
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertNotIn("tokens", payload["messages"][1]["content"])

    def test_deterministic_consensus_selects_only_independent_support(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "Jalə Samsung A50"),
                candidate("second", "Jalə Samsung A57"),
                candidate("third", "Zalə Samsung A57"),
            ],
            merge_gap=0,
        )
        decisions = build_consensus_decisions(lattice)["decisions"]
        by_region = {
            region["region_id"]: (region, decision)
            for region, decision in zip(lattice["regions"], decisions)
        }
        name_region, name_decision = next(
            pair
            for pair in by_region.values()
            if any("Jalə" in variant["text"] for variant in pair[0]["variants"])
        )
        model_region, model_decision = next(
            pair
            for pair in by_region.values()
            if any("A57" in variant["text"] for variant in pair[0]["variants"])
        )
        self.assertEqual(
            name_region["variants"][name_decision["variant_index"]]["text"], "Jalə"
        )
        self.assertEqual(
            model_region["variants"][model_decision["variant_index"]]["text"], "A57"
        )
        self.assertGreaterEqual(name_decision["confidence"], 0.82)
        self.assertGreaterEqual(model_decision["confidence"], 0.82)

    def test_correlated_gemini_models_count_as_one_family(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("openai/gpt-transcribe", "Samsung A50 modelidir"),
                candidate("google/gemini-3.6-flash", "Samsung A57 modelidir"),
                candidate("google/gemini-3.7-flash", "Samsung A57 modelidir"),
            ]
        )
        changed = next(
            variant
            for variant in lattice["regions"][0]["variants"]
            if variant["text"] == "A57"
        )
        self.assertEqual(changed["support_count"], 2)
        self.assertEqual(changed["support_family_count"], 1)
        decision = build_consensus_decisions(lattice)["decisions"][0]
        self.assertIsNone(decision["variant_index"])

    def test_two_distinct_model_families_can_support_a_change(self) -> None:
        local = candidate("local/azerbaijani-whisper", "Samsung A57 modelidir")
        local["model_family"] = "whisper"
        lattice = build_disagreement_regions(
            [
                candidate("openai/gpt-transcribe", "Samsung A50 modelidir"),
                candidate("google/gemini-3.7-flash", "Samsung A57 modelidir"),
                local,
            ]
        )
        decision = build_consensus_decisions(lattice)["decisions"][0]
        selected = lattice["regions"][0]["variants"][decision["variant_index"]]
        self.assertEqual(selected["text"], "A57")
        self.assertEqual(selected["support_family_count"], 2)

    def test_token_consensus_cannot_delete_primary_words(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "Xanım mən ödəniş etmək"),
                candidate("second", "Xanımın ödənişini eləmək"),
                candidate("third", "Xanım ödəniş etmək"),
            ]
        )
        decision = build_consensus_decisions(lattice)["decisions"][0]
        self.assertIsNone(decision["variant_index"])
        self.assertEqual(decision["reason_code"], "uncertain")

    def test_apply_gate_rejects_supported_word_deletion_without_audio(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "sizə zəng eləyə bilmirlər"),
                candidate("second", "sizə zəng eləmirlər"),
                candidate("third", "sizə zəng eləmirlər"),
            ]
        )
        decisions = build_consensus_decisions(lattice)
        tokens, audit = apply_decisions(lattice=lattice, decisions=decisions)
        self.assertEqual(" ".join(tokens), "sizə zəng eləyə bilmirlər")
        self.assertEqual(
            audit[0]["reason"], "word_count_change_requires_audio_review"
        )

    def test_digit_phrase_requires_exact_multi_model_support(self) -> None:
        lattice = build_disagreement_regions(
            [
                candidate("primary", "nömrə 055 477"),
                candidate("second", "nömrə 051 477"),
                candidate("third", "nömrə 051 77"),
            ]
        )
        region = lattice["regions"][0]
        composed = next(
            variant for variant in region["variants"] if variant["text"] == "051 477"
        )
        tokens, audit = apply_decisions(
            lattice=lattice,
            decisions={
                "decisions": [
                    {
                        "region_id": region["region_id"],
                        "variant_index": composed["index"],
                        "confidence": 0.9,
                        "reason_code": "entity_consensus",
                        "rationale": "Individual positions agree.",
                    }
                ]
            },
        )
        self.assertEqual(" ".join(tokens), "nömrə 055 477")
        self.assertEqual(
            audit[0]["reason"], "critical_entity_requires_two_models"
        )


if __name__ == "__main__":
    unittest.main()
