from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
import wave
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

import numpy as np

from azcall.production_ensemble import (
    ProductionEnsembleConfig,
    ProductionEnsembleEnhancer,
    _acoustic_medoid_candidate,
    _acoustic_selection_gate,
    _guarded_pairwise_candidate,
    _local_text_candidate,
    _measured_route_readiness,
    _provider_failure_detail,
    _production_rover_candidate,
    _runtime_ensemble_evidence,
    _validate_provider_transcript_density,
    production_ensemble_config_from_env,
    safe_configuration,
    write_normalized_wav,
    write_level_normalized_wav,
)
from azcall.openrouter_audio_chat import ProviderContentFilteredError
from azcall.production_batch_cli import (
    _all_summary_rows,
    _cached_result,
    _export_results_to_packet,
    _measured_route_complete,
    _role_audit_repairable,
    _summary_row,
)


def write_test_wav(path: Path) -> None:
    samples = (np.sin(2 * np.pi * 220 * np.arange(8000) / 8000) * 3000).astype(
        "<i2"
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())


def local_result(path: Path) -> dict:
    words = [
        {"start": 0.0, "end": 0.2, "text": "Salam", "role": "operator"},
        {"start": 0.2, "end": 0.4, "text": "buyurun", "role": "operator"},
        {"start": 0.5, "end": 0.7, "text": "Salam", "role": "customer"},
        {"start": 0.7, "end": 0.9, "text": "kömək", "role": "customer"},
        {"start": 0.9, "end": 1.0, "text": "istəyirəm", "role": "customer"},
    ]
    return {
        "pipeline_version": "test",
        "source_id": "source-a",
        "operator_name": None,
        "audio": {"path": str(path), "duration_sec": 1.0},
        "selected_pass": "primary",
        "transcript": {
            "model": "azerbaijani-whisper",
            "text": "Salam buyurun Salam kömək istəyirəm",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Salam buyurun Salam kömək istəyirəm",
                    "words": words,
                }
            ],
        },
        "quality": {"decision": "accepted", "score": 0.8, "findings": []},
        "role_mapping": {"0": "operator", "1": "customer"},
        "role_confidence": 0.8,
        "attempts": [],
    }


class ProductionEnsembleTests(unittest.TestCase):
    def test_provider_failure_detail_classifies_credit_limit(self) -> None:
        detail = _provider_failure_detail(
            RuntimeError("OpenRouter audio chat HTTP 402: requires at least $0.50")
        )
        self.assertEqual(detail["error_code"], "PROVIDER_CREDIT_REQUIRED")
        self.assertIn("balance", detail["remedy"])

    def test_provider_failure_detail_classifies_safety_abstention(self) -> None:
        detail = _provider_failure_detail(
            ProviderContentFilteredError("provider safety policy")
        )
        self.assertEqual(detail["error_code"], "PROVIDER_CONTENT_FILTERED")
        self.assertIn("fallback", detail["remedy"])

    def test_provider_transcript_density_fails_closed(self) -> None:
        result = {
            "transcript": {
                "text": " ".join(["söz"] * 61),
                "segments": [],
            }
        }

        with self.assertRaisesRegex(ValueError, "61 words.*maximum 60"):
            _validate_provider_transcript_density(result, duration_sec=10.0)

    def test_provider_transcript_density_accepts_conservative_boundary(self) -> None:
        result = {
            "transcript": {
                "text": " ".join(["söz"] * 60),
                "segments": [],
            }
        }

        self.assertIs(
            _validate_provider_transcript_density(result, duration_sec=10.0),
            result,
        )

    def test_runtime_ensemble_score_reflects_route_and_role_evidence(self) -> None:
        metrics = {
            "confidence_components": {
                "kind": "runtime_evidence_not_human_gold_accuracy"
            }
        }
        degraded, _ = _runtime_ensemble_evidence(
            local_score=0.72,
            local_metrics=metrics,
            measured_route={
                "required_text_models": ["a", "b", "c", "d"],
                "completed_text_models": ["a", "b"],
            },
            role_assignment_confidence=0.5,
        )
        complete, complete_metrics = _runtime_ensemble_evidence(
            local_score=0.72,
            local_metrics=metrics,
            measured_route={
                "required_text_models": ["a", "b", "c", "d"],
                "completed_text_models": ["a", "b", "c", "d"],
            },
            role_assignment_confidence=1.0,
        )
        self.assertGreater(complete, degraded)
        self.assertEqual(
            complete_metrics["ensemble_evidence"]["measured_route_coverage"],
            1.0,
        )

    def config(self) -> ProductionEnsembleConfig:
        return ProductionEnsembleConfig(
            openrouter_api_key="openrouter-secret",
            elevenlabs_api_key="elevenlabs-secret",
            elevenlabs_text_only=False,
            audio_chat_models=("google/gemini-3.7-flash",),
            stt_models=("openai/gpt-transcribe",),
            role_aware_audio_models=(),
            retry_backoff_sec=0.0,
        )

    def test_combines_cloud_text_scribe_roles_and_role_consensus(self) -> None:
        text = "Salam buyurun Salam kömək istəyirəm"

        def audio_chat(**kwargs):
            response_text = (
                json.dumps(
                    {
                        "segments": [
                            {
                                "role": "operator",
                                "text": text,
                                "overlap": False,
                            }
                        ]
                    }
                )
                if kwargs.get("role_aware")
                else text
            )
            return {"usage": {"cost": 0.01}}, response_text, 0.1

        def stt(**kwargs):
            return {"text": text, "usage": {"cost": 0.02}}, 0.1

        def elevenlabs(**kwargs):
            return (
                {
                    "text": text,
                    "language_code": "aze",
                    "words": [
                        {"type": "word", "text": "Salam", "start": 0.0, "end": 0.2, "speaker_id": "agent"},
                        {"type": "word", "text": "buyurun", "start": 0.2, "end": 0.4, "speaker_id": "agent"},
                        {"type": "word", "text": "Salam", "start": 0.5, "end": 0.7, "speaker_id": "customer"},
                        {"type": "word", "text": "kömək", "start": 0.7, "end": 0.9, "speaker_id": "customer"},
                        {"type": "word", "text": "istəyirəm", "start": 0.9, "end": 1.0, "speaker_id": "customer"},
                    ],
                },
                0.1,
            )

        def role_auditor(*, result, model, **kwargs):
            assignments = [
                {
                    "index": index,
                    "role": segment["role"],
                    "confidence": 0.95,
                }
                for index, segment in enumerate(result["transcript"]["segments"])
            ]
            from azcall.role_audit import _segment_digest

            return {
                "source_id": result["source_id"],
                "segment_digest": _segment_digest(result),
                "model": model,
                "assignments": assignments,
                "usage": {"cost": 0.001},
            }

        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.audio"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                self.config(),
                audio_chat_transcriber=audio_chat,
                stt_transcriber=stt,
                elevenlabs_transcriber=elevenlabs,
                role_auditor=role_auditor,
            )
            result = enhancer(audio, local_result(audio))

        self.assertEqual(result["selected_pass"], "cloud_ensemble")
        self.assertTrue(result["pipeline_version"].endswith("+cloud-ensemble-v1"))
        self.assertEqual(result["ensemble"]["provider_failure_count"], 0)
        self.assertEqual(
            result["role_identity"]["source"],
            "three_model_text_role_consensus_with_guarded_context_resolver",
        )
        self.assertEqual(result["ensemble"]["role_audit"]["review_segment_count"], 0)
        self.assertIn("text_review_regions", result["ensemble"])
        self.assertEqual(result["quality"]["decision"], "review_required")
        self.assertEqual(result["quality"]["score"], 0.8)
        self.assertEqual(
            result["quality"]["score_basis"],
            "runtime_ensemble_evidence",
        )
        self.assertEqual(
            {word["role"] for segment in result["transcript"]["segments"] for word in segment["words"]},
            {"operator", "customer"},
        )

    def test_validated_selector_runs_end_to_end_and_marks_measured_route_ready(self) -> None:
        def candidate(model: str) -> dict:
            return {
                "source_id": "source-a",
                "provider": "soniox" if model == "stt-async-v5" else "test",
                "model": model,
                "model_family": model,
                "capabilities": {"word_timestamps_returned": True},
                "transcript": {
                    "text": "Salam buyurun",
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.0,
                            "speaker": "speaker_0",
                            "role": "operator",
                            "text": "Salam buyurun",
                            "words": [
                                {
                                    "text": "Salam",
                                    "start": 0.0,
                                    "end": 0.4,
                                    "speaker": "speaker_0",
                                    "role": "operator",
                                },
                                {
                                    "text": "buyurun",
                                    "start": 0.4,
                                    "end": 1.0,
                                    "speaker": "speaker_0",
                                    "role": "operator",
                                },
                            ],
                        }
                    ],
                },
                "summary": {"cost": 0.0},
                "usage": {"cost": 0.0},
            }

        config = ProductionEnsembleConfig(
            openrouter_api_key="openrouter-secret",
            elevenlabs_api_key="elevenlabs-secret",
            gemini_api_key="gemini-secret",
            acoustic_adjudicator_enabled=True,
            validated_selector_enabled=True,
            soniox_api_key="soniox-secret",
            soniox_enabled=True,
            audio_chat_models=(
                "google/gemini-3.7-flash",
                "google/gemini-3.5-flash",
            ),
            stt_models=(),
            role_aware_audio_models=(),
            require_measured_route=True,
            retry_backoff_sec=0.0,
        )
        enhancer = ProductionEnsembleEnhancer(config)
        rover_candidate = candidate("local/test-rover")
        rover_candidate["configuration"] = {"selector_enabled": False}
        rover_candidate["numeric_anchor_shadow"] = {"selected": False}

        def audio_candidate(_path, _source_id, _duration, model):
            return candidate(model)

        def acoustic(**kwargs):
            anchor = kwargs["production_result"]
            rows = {
                name: candidate(f"candidate-{name}")
                for name in ("production", "c1", "c9", "c10", "c11", "c13", "c4")
            }
            return (
                anchor,
                {"status": "completed_baseline_retained"},
                rows,
            )

        seen: dict = {}

        def selector(*, anchor_result, candidates):
            seen["candidate_names"] = list(candidates)
            seen["source_ids"] = {
                value["source_id"] for value in candidates.values()
            }
            evidence = {
                "status": "anchor_retained",
                "strategy": "representative-source-cv-level-consensus-selector-v2",
            }
            return anchor_result, evidence

        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.audio"
            write_test_wav(audio)
            with (
                mock.patch.object(
                    enhancer,
                    "_audio_chat_candidate",
                    side_effect=audio_candidate,
                ),
                mock.patch.object(
                    enhancer,
                    "_soniox_candidate",
                    return_value=candidate("stt-async-v5"),
                ),
                mock.patch.object(
                    enhancer,
                    "_role_candidate",
                    return_value=candidate("scribe_v2"),
                ),
                mock.patch.object(
                    enhancer,
                    "_gemini_transcribe_candidate",
                    return_value=candidate("gemini-3.5-transcribe"),
                ),
                mock.patch.object(
                    enhancer,
                    "_run_role_audits",
                    return_value=([], []),
                ),
                mock.patch.object(
                    enhancer,
                    "_run_acoustic_adjudicator",
                    side_effect=acoustic,
                ),
                mock.patch(
                    "azcall.production_ensemble.select_validated_candidate",
                    side_effect=selector,
                ),
                mock.patch(
                    "azcall.production_ensemble._production_rover_candidate",
                    return_value=rover_candidate,
                ),
            ):
                result = enhancer(audio, local_result(audio))

        self.assertIn("candidate_names", seen, result)
        self.assertEqual(
            seen["candidate_names"],
            [
                "production",
                "c1",
                "c9",
                "c10",
                "c11",
                "c13",
                "c4",
                "gemini35",
                "level",
            ],
        )
        self.assertEqual(seen["source_ids"], {"source-a"})
        self.assertEqual(result["ensemble"]["measured_route"]["status"], "ready")
        self.assertEqual(
            result["ensemble"]["validated_candidate_selector"]["status"],
            "anchor_retained",
        )
        self.assertEqual(
            result["ensemble"]["validated_candidate_selector"]
            ["semantic_cascade"]["status"],
            "anchor_retained",
        )
        self.assertFalse(result["ensemble"]["reported_cost_complete"])
        self.assertEqual(
            result["ensemble"]["unpriced_provider_stages"],
            ["gemini_acoustic_adjudication", "gemini_3_5_transcribe"],
        )
        self.assertTrue(
            result["pipeline_version"].endswith(
                "+cloud-acoustic-validated-cascade-v6"
            )
        )

    def test_cascade_gemini_views_do_not_run_when_base_view_fails(self) -> None:
        enhancer = ProductionEnsembleEnhancer(
            ProductionEnsembleConfig(
                openrouter_api_key="openrouter-secret",
                elevenlabs_api_key="elevenlabs-secret",
            )
        )
        dependency = Future()
        dependency.set_exception(RuntimeError("base failed"))

        with mock.patch.object(enhancer, "_gemini_transcribe_candidate") as run:
            with self.assertRaisesRegex(RuntimeError, "base failed"):
                enhancer._gemini_transcribe_candidate_after(
                    dependency,
                    Path("unused.wav"),
                    "source-a",
                    custom_vocabulary=("Kontakt Home",),
                )

        run.assert_not_called()

    def test_final_result_preserves_verified_pbx_roles(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.audio"
            write_test_wav(audio)
            local = local_result(audio)
            local["attempts"] = [
                {
                    "name": "primary",
                    "role_source": "pbx_channel",
                    "operator_channel": 0,
                }
            ]
            local["diarization"] = {
                "strategy": "stereo_channels",
                "turns": [
                    {"start": 0.0, "end": 0.45, "speaker": 0},
                    {"start": 0.45, "end": 1.0, "speaker": 1},
                ],
                "overlap_intervals": [],
            }
            hybrid = {
                "source_id": "source-a",
                "role_mapping": {"cloud": "operator"},
                "role_identity": {"verified": False, "source": "cloud"},
                "role_audit": {
                    "segment_count": 1,
                    "resolved_segment_count": 1,
                },
                "transcript": {
                    "text": "Salam buyurun Salam kömək istəyirəm",
                    "segments": [
                        {
                            "words": [
                                {
                                    "start": word["start"],
                                    "end": word["end"],
                                    "text": word["text"],
                                    "speaker": "cloud",
                                    "role": "operator",
                                    "overlap": False,
                                }
                                for word in local["transcript"]["segments"][0]["words"]
                            ]
                        }
                    ],
                },
            }
            result = ProductionEnsembleEnhancer(self.config())._final_result(
                local_result=local,
                hybrid=hybrid,
                selection={"selected_models": ["test"]},
                adjudication={},
                cloud_text_results=[],
                chunked_text_result=None,
                role_aware_results=[],
                role_result={"summary": {}},
                role_audits=[],
                context_role_audits=[],
                guard_findings=[],
                failures=[],
                measured_route={"status": "ready"},
                elapsed_sec=0.1,
            )

        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual(
            [word["role"] for word in words],
            ["operator", "operator", "customer", "customer", "customer"],
        )
        self.assertEqual(result["role_identity"]["source"], "pbx_channel")
        self.assertEqual(result["role_confidence"], 1.0)
        self.assertEqual(
            result["ensemble"]["verified_local_role_transfer"]["word_coverage"],
            1.0,
        )

    def test_provider_failure_returns_explicit_local_degraded_result(self) -> None:
        def failed(**kwargs):
            raise RuntimeError("provider unavailable")

        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.audio"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                self.config(),
                audio_chat_transcriber=failed,
                stt_transcriber=failed,
                elevenlabs_transcriber=failed,
            )
            result = enhancer(audio, local_result(audio))

        self.assertEqual(result["selected_pass"], "local_degraded_fallback")
        self.assertEqual(result["ensemble"]["status"], "degraded_review_required")
        self.assertGreaterEqual(result["ensemble"]["provider_failure_count"], 3)
        self.assertEqual(
            result["quality"]["findings"][0]["code"],
            "CLOUD_ENSEMBLE_UNAVAILABLE",
        )
        self.assertEqual(result["quality"]["score"], 0.8)
        self.assertEqual(result["ensemble"]["local_selected_pass"], "primary")

    def test_normalizes_extensionless_container_to_wav(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.audio"
            target = Path(root) / "normalized.wav"
            write_test_wav(source)
            write_normalized_wav(source, target)
            with wave.open(str(target), "rb") as audio:
                self.assertEqual(audio.getframerate(), 8000)
                self.assertEqual(audio.getnchannels(), 1)

    def test_level_normalization_removes_dc_and_uses_robust_peak(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.wav"
            target = Path(root) / "level.wav"
            samples = np.array([1000, 2000, 3000, 4000] * 2000, dtype="<i2")
            with wave.open(str(source), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(8000)
                output.writeframes(samples.tobytes())

            write_level_normalized_wav(
                source, target, percentile=100.0, target_peak=0.5
            )

            with wave.open(str(target), "rb") as audio:
                rendered = np.frombuffer(
                    audio.readframes(audio.getnframes()), dtype="<i2"
                )
            self.assertEqual(round(float(rendered.mean())), 0)
            self.assertLessEqual(int(np.max(np.abs(rendered.astype(np.int32)))), 16384)
            self.assertGreater(int(np.max(np.abs(rendered.astype(np.int32)))), 16382)

    def test_environment_gate_requires_both_provider_keys(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"AZCALL_CLOUD_ENSEMBLE_ENABLED": "false"},
            clear=True,
        ):
            self.assertIsNone(production_ensemble_config_from_env())
        with mock.patch.dict(
            os.environ,
            {
                "AZCALL_CLOUD_ENSEMBLE_ENABLED": "true",
                "OPENROUTER_API_KEY": "openrouter-secret",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "ELEVENLABS_API_KEY"):
                production_ensemble_config_from_env()

    def test_environment_enables_soniox_without_exposing_its_key(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "AZCALL_CLOUD_ENSEMBLE_ENABLED": "true",
                "OPENROUTER_API_KEY": "openrouter-secret",
                "ELEVENLABS_API_KEY": "elevenlabs-secret",
                "SONIOX_API_KEY": "soniox-secret",
                "AZCALL_SONIOX_ENABLED": "true",
                "AZCALL_SONIOX_LANGUAGE_HINTS": "az",
            },
            clear=True,
        ):
            config = production_ensemble_config_from_env()

        self.assertIsNotNone(config)
        self.assertTrue(config.soniox_enabled)
        self.assertEqual(config.soniox_language_hints, ("az",))
        self.assertTrue(config.rover_enabled)
        self.assertTrue(config.require_measured_route)
        self.assertTrue(config.exclude_system_prompts)
        self.assertNotIn("soniox-secret", json.dumps(safe_configuration(config)))

    def test_environment_enables_acoustic_adjudicator_without_exposing_key(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "AZCALL_CLOUD_ENSEMBLE_ENABLED": "true",
                "OPENROUTER_API_KEY": "openrouter-secret",
                "ELEVENLABS_API_KEY": "elevenlabs-secret",
                "SONIOX_API_KEY": "soniox-secret",
                "AZCALL_SONIOX_ENABLED": "true",
                "GEMINI_API_KEY": "gemini-secret",
            },
            clear=True,
        ):
            config = production_ensemble_config_from_env()

        self.assertIsNotNone(config)
        self.assertTrue(config.acoustic_adjudicator_enabled)
        exported = json.dumps(safe_configuration(config))
        self.assertIn("gemini-3.7-flash", exported)
        self.assertNotIn("gemini-secret", exported)

    def test_environment_enables_validated_selector_without_exposing_key(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "AZCALL_CLOUD_ENSEMBLE_ENABLED": "true",
                "OPENROUTER_API_KEY": "openrouter-secret",
                "ELEVENLABS_API_KEY": "elevenlabs-secret",
                "SONIOX_API_KEY": "soniox-secret",
                "AZCALL_SONIOX_ENABLED": "true",
                "GEMINI_API_KEY": "gemini-secret",
                "AZCALL_VALIDATED_SELECTOR_ENABLED": "true",
            },
            clear=True,
        ):
            config = production_ensemble_config_from_env()

        self.assertIsNotNone(config)
        self.assertTrue(config.validated_selector_enabled)
        self.assertEqual(
            config.validated_selector_transcribe_model,
            "gemini-3.5-transcribe",
        )
        self.assertEqual(
            config.validated_selector_level_model,
            "google/gemini-3.7-flash",
        )
        exported = json.dumps(safe_configuration(config))
        self.assertIn(
            "representative-source-cv-level-consensus-selector-v2", exported
        )
        self.assertIn("union-source-cv-pairwise-semantic-cascade-v1", exported)
        self.assertIn('"validated_selector_domain_vocabulary_count": 13', exported)
        self.assertNotIn("gemini-secret", exported)

    def test_validated_selector_requires_acoustic_adjudicator(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires the acoustic adjudicator"):
            ProductionEnsembleConfig(
                openrouter_api_key="openrouter-secret",
                elevenlabs_api_key="elevenlabs-secret",
                validated_selector_enabled=True,
            )

    def test_acoustic_medoid_is_gold_free_and_family_balanced(self) -> None:
        def result(model: str, text: str, role: str = "operator") -> dict:
            return {
                "source_id": "source-a",
                "model": model,
                "transcript": {
                    "text": text,
                    "segments": [{"role": role, "text": text}],
                },
            }

        medoid, evidence = _acoustic_medoid_candidate(
            production_result=result("production", "Salam buyurun"),
            soniox_result=result("stt-async-v5", "Salam buyur"),
            scribe_result=result("scribe_v2", "Salam buyurun"),
        )

        self.assertEqual(evidence["candidate_order"], ["production", "soniox", "scribe"])
        self.assertFalse(evidence["gold_used"])
        self.assertEqual(medoid["transcript"]["text"], "Salam buyurun")

    def test_two_pass_acoustic_adjudicator_preserves_soniox_timing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "call.wav"
            write_test_wav(audio)
            production = {
                "source_id": "source-a",
                "model": "production",
                "transcript": {
                    "text": "Kod 100",
                    "segments": [
                        {"role": "operator", "text": "Kod 100"}
                    ],
                },
            }
            soniox = {
                "source_id": "source-a",
                "model": "stt-async-v5",
                "capabilities": {"word_timestamps_returned": True},
                "transcript": {
                    "text": "Kod 100",
                    "segments": [
                        {
                            "role": "unknown",
                            "speaker": "speaker_0",
                            "text": "Kod 100",
                            "words": [
                                {"text": "Kod", "start": 0.0, "end": 0.4, "speaker": "speaker_0", "role": "unknown"},
                                {"text": "100", "start": 0.4, "end": 0.9, "speaker": "speaker_0", "role": "unknown"},
                            ],
                        }
                    ],
                },
            }
            scribe = {
                "source_id": "source-a",
                "model": "scribe_v2",
                "transcript": {
                    "text": "Kod 200",
                    "segments": [{"role": "unknown", "text": "Kod 200"}],
                },
            }

            def adjudicator(**kwargs):
                role = (
                    "operator"
                    if kwargs["prompt_version"] == "conservative-verbatim-v1"
                    else "customer"
                )
                return {
                    "source_id": kwargs["first"]["source_id"],
                    "model": kwargs["model"],
                    "transcript": {
                        "text": "Kod 200",
                        "segments": [{"role": role, "text": "Kod 200"}],
                    },
                }

            enhancer = ProductionEnsembleEnhancer(
                ProductionEnsembleConfig(
                    openrouter_api_key="openrouter-secret",
                    elevenlabs_api_key="elevenlabs-secret",
                    gemini_api_key="gemini-secret",
                    acoustic_adjudicator_enabled=True,
                    soniox_api_key="soniox-secret",
                    soniox_enabled=True,
                ),
                acoustic_adjudicator=adjudicator,
            )
            enhanced, evidence, _candidates = enhancer._run_acoustic_adjudicator(
                audio_path=audio,
                source_id="source-a",
                production_result=production,
                soniox_result=soniox,
                scribe_result=scribe,
            )

        words = enhanced["transcript"]["segments"][0]["words"]
        self.assertEqual([(word["start"], word["end"]) for word in words], [(0.0, 0.4), (0.4, 0.9)])
        self.assertEqual({word["role"] for word in words}, {"customer"})
        self.assertEqual(evidence["status"], "selected")
        self.assertEqual(evidence["pass_count"], 2)

    def test_acoustic_gate_retains_baseline_without_numeric_change(self) -> None:
        def result(text: str) -> dict:
            return {
                "transcript": {
                    "text": text,
                    "segments": [{"role": "unknown", "text": text}],
                }
            }

        gate = _acoustic_selection_gate(
            production_result=result("Salam buyurun"),
            acoustic_result=result("Salam siz buyurun"),
            soniox_result=result("Salam buyurun"),
        )

        self.assertFalse(gate["selected"])
        self.assertEqual(gate["rejection_reasons"], ["NO_NUMERIC_SEQUENCE_CHANGE"])
        self.assertFalse(gate["gold_used"])

    def test_acoustic_adjudicator_retains_baseline_after_one_non_numeric_pass(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "call.wav"
            write_test_wav(audio)

            def result(model: str, text: str) -> dict:
                return {
                    "source_id": "source-a",
                    "model": model,
                    "transcript": {
                        "text": text,
                        "segments": [{"role": "operator", "text": text}],
                    },
                }

            calls: list[str] = []

            def adjudicator(**kwargs):
                calls.append(kwargs["prompt_version"])
                return {
                    "source_id": kwargs["first"]["source_id"],
                    "model": kwargs["model"],
                    "transcript": {
                        "text": "Salam əlavə",
                        "segments": [
                            {"role": "operator", "text": "Salam əlavə"}
                        ],
                    },
                }

            enhancer = ProductionEnsembleEnhancer(
                ProductionEnsembleConfig(
                    openrouter_api_key="openrouter-secret",
                    elevenlabs_api_key="elevenlabs-secret",
                    gemini_api_key="gemini-secret",
                    acoustic_adjudicator_enabled=True,
                    soniox_api_key="soniox-secret",
                    soniox_enabled=True,
                ),
                acoustic_adjudicator=adjudicator,
            )
            enhanced, evidence, _candidates = enhancer._run_acoustic_adjudicator(
                audio_path=audio,
                source_id="source-a",
                production_result=result("production", "Salam"),
                soniox_result=result("stt-async-v5", "Salam"),
                scribe_result=result("scribe_v2", "Salam"),
            )

        self.assertEqual(enhanced["transcript"]["text"], "Salam")
        self.assertEqual(evidence["status"], "completed_baseline_retained")
        self.assertEqual(evidence["pass_count"], 1)
        self.assertEqual(calls, ["conservative-verbatim-v1"])

    def test_selector_collects_second_acoustic_pass_when_numeric_gate_retains_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "call.wav"
            write_test_wav(audio)

            def result(model: str, text: str) -> dict:
                return {
                    "source_id": "source-a",
                    "model": model,
                    "transcript": {
                        "text": text,
                        "segments": [{"role": "operator", "text": text}],
                    },
                }

            calls: list[str] = []

            def adjudicator(**kwargs):
                calls.append(kwargs["prompt_version"])
                return {
                    "source_id": kwargs["first"]["source_id"],
                    "model": kwargs["model"],
                    "transcript": {
                        "text": "Salam əlavə",
                        "segments": [
                            {"role": "operator", "text": "Salam əlavə"}
                        ],
                    },
                }

            enhancer = ProductionEnsembleEnhancer(
                ProductionEnsembleConfig(
                    openrouter_api_key="openrouter-secret",
                    elevenlabs_api_key="elevenlabs-secret",
                    gemini_api_key="gemini-secret",
                    acoustic_adjudicator_enabled=True,
                    validated_selector_enabled=True,
                    soniox_api_key="soniox-secret",
                    soniox_enabled=True,
                ),
                acoustic_adjudicator=adjudicator,
            )
            enhanced, evidence, candidates = enhancer._run_acoustic_adjudicator(
                audio_path=audio,
                source_id="source-a",
                production_result=result("production", "Salam"),
                soniox_result=result("stt-async-v5", "Salam"),
                scribe_result=result("scribe_v2", "Salam"),
            )

        self.assertEqual(enhanced["transcript"]["text"], "Salam")
        self.assertEqual(evidence["status"], "completed_baseline_retained")
        self.assertEqual(evidence["pass_count"], 2)
        self.assertEqual(
            calls,
            ["conservative-verbatim-v1", "conservative-multi-evidence-v3"],
        )
        self.assertEqual(
            list(candidates),
            ["production", "c1", "c9", "c10", "c11", "c13", "c4"],
        )
        self.assertEqual(
            {candidate["source_id"] for candidate in candidates.values()},
            {"source-a"},
        )

    def test_acoustic_gate_rejects_unsupported_adjacent_numeric_duplicate(self) -> None:
        def result(text: str) -> dict:
            return {
                "transcript": {
                    "text": text,
                    "segments": [{"role": "unknown", "text": text}],
                }
            }

        rejected = _acoustic_selection_gate(
            production_result=result("Kod 1"),
            acoustic_result=result("Kod 1 1"),
            soniox_result=result("Kod 1"),
        )
        supported = _acoustic_selection_gate(
            production_result=result("Kod 1"),
            acoustic_result=result("Kod 1 1"),
            soniox_result=result("Kod 1 1"),
        )

        self.assertFalse(rejected["selected"])
        self.assertTrue(rejected["unsupported_duplicate_extension"])
        self.assertTrue(supported["selected"])

    def test_environment_configures_guarded_sortformer_postprocessing(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "AZCALL_CLOUD_ENSEMBLE_ENABLED": "true",
                "OPENROUTER_API_KEY": "openrouter-secret",
                "ELEVENLABS_API_KEY": "elevenlabs-secret",
                "AZCALL_REQUIRE_MEASURED_ROUTE": "false",
                "AZCALL_SORTFORMER_ENABLED": "true",
                "AZCALL_SORTFORMER_ONSET": "0.4",
                "AZCALL_SORTFORMER_OFFSET": "0.35",
                "AZCALL_SORTFORMER_CONSERVATIVE_ONSET": "0.6",
                "AZCALL_SORTFORMER_CONSERVATIVE_OFFSET": "0.5",
                "AZCALL_SORTFORMER_RECOVERY_ONSET": "0.3",
                "AZCALL_SORTFORMER_RECOVERY_OFFSET": "0.2",
            },
            clear=True,
        ):
            config = production_ensemble_config_from_env()

        self.assertIsNotNone(config)
        self.assertTrue(config.sortformer_enabled)
        self.assertEqual(config.sortformer_onset, 0.4)
        self.assertEqual(config.sortformer_offset, 0.35)
        self.assertEqual(config.sortformer_conservative_onset, 0.6)
        self.assertEqual(config.sortformer_conservative_offset, 0.5)
        self.assertEqual(config.sortformer_recovery_onset, 0.3)
        self.assertEqual(config.sortformer_recovery_offset, 0.2)
        exported = safe_configuration(config)
        self.assertEqual(exported["sortformer_onset"], 0.4)
        self.assertEqual(exported["sortformer_conservative_onset"], 0.6)
        self.assertEqual(exported["sortformer_recovery_onset"], 0.3)

    def test_sortformer_offset_cannot_exceed_onset(self) -> None:
        with self.assertRaisesRegex(ValueError, "sortformer_offset"):
            ProductionEnsembleConfig(
                openrouter_api_key="openrouter-secret",
                elevenlabs_api_key="elevenlabs-secret",
                sortformer_onset=0.4,
                sortformer_offset=0.5,
            )

    def test_sortformer_recovery_offset_cannot_exceed_onset(self) -> None:
        with self.assertRaisesRegex(ValueError, "sortformer_recovery_offset"):
            ProductionEnsembleConfig(
                openrouter_api_key="openrouter-secret",
                elevenlabs_api_key="elevenlabs-secret",
                sortformer_recovery_onset=0.2,
                sortformer_recovery_offset=0.3,
            )

    def test_measured_route_configuration_rejects_missing_primary_provider(self) -> None:
        with self.assertRaisesRegex(ValueError, "stt-async-v5"):
            ProductionEnsembleConfig(
                openrouter_api_key="openrouter-secret",
                elevenlabs_api_key="elevenlabs-secret",
                require_measured_route=True,
            )

    def test_measured_route_readiness_requires_four_text_models_and_soniox_clock(self) -> None:
        complete = [
            {"model": model}
            for model in (
                "google/gemini-3.7-flash",
                "google/gemini-3.5-flash",
                "stt-async-v5",
                "scribe_v2",
            )
        ]
        ready = _measured_route_readiness(
            text_results=complete,
            timing_result={"model": "stt-async-v5"},
            selection={"selection_status": "cross_validated_word_level_rover"},
        )
        degraded = _measured_route_readiness(
            text_results=complete[:-1],
            timing_result={"model": "stt-async-v5"},
            selection={"selection_status": "degraded_single_text_candidate"},
        )

        self.assertEqual(ready["status"], "ready")
        self.assertEqual(degraded["status"], "degraded")
        self.assertEqual(degraded["missing_text_models"], ["scribe_v2"])
        self.assertFalse(degraded["rover_applied"])

        guarded_ready = _measured_route_readiness(
            text_results=complete,
            timing_result={"model": "stt-async-v5"},
            selection={"selection_status": "cross_validated_word_level_rover"},
            acoustic_adjudicator_required=True,
            acoustic_adjudication={"status": "completed_baseline_retained"},
        )
        self.assertEqual(guarded_ready["status"], "ready")
        self.assertTrue(guarded_ready["acoustic_adjudicator_completed"])
        self.assertFalse(guarded_ready["acoustic_adjudicator_selected"])

        selector_degraded = _measured_route_readiness(
            text_results=complete,
            timing_result={"model": "stt-async-v5"},
            selection={"selection_status": "cross_validated_word_level_rover"},
            acoustic_adjudicator_required=True,
            acoustic_adjudication={"status": "completed_baseline_retained"},
            validated_selector_required=True,
            validated_selector={"status": "unavailable_anchor_retained"},
        )
        selector_ready = _measured_route_readiness(
            text_results=complete,
            timing_result={"model": "stt-async-v5"},
            selection={"selection_status": "cross_validated_word_level_rover"},
            acoustic_adjudicator_required=True,
            acoustic_adjudication={"status": "completed_baseline_retained"},
            validated_selector_required=True,
            validated_selector={"status": "anchor_retained"},
        )
        self.assertEqual(selector_degraded["status"], "degraded")
        self.assertFalse(selector_degraded["validated_selector_completed"])
        self.assertEqual(selector_ready["status"], "ready")
        self.assertTrue(selector_ready["validated_selector_completed"])

    def test_measured_route_accepts_one_safety_abstention_with_guarded_fallback(self) -> None:
        text_results = [
            {"model": model}
            for model in (
                "google/gemini-3.5-flash",
                "stt-async-v5",
                "scribe_v2",
            )
        ]
        readiness = _measured_route_readiness(
            text_results=text_results,
            timing_result={"model": "stt-async-v5"},
            selection={
                "selection_status": "guarded_pairwise_cloud_fallback",
                "gate": {"status": "accepted"},
            },
            failures=[
                {
                    "stage": "role_aware_audio",
                    "model": "google/gemini-3.7-flash",
                    "error_code": "PROVIDER_CONTENT_FILTERED",
                }
            ],
        )

        self.assertEqual(
            readiness["status"], "ready_with_guarded_provider_fallback"
        )
        self.assertTrue(readiness["guarded_provider_fallback_applied"])

    def test_soniox_candidate_is_normalized_with_pipeline_source_id(self) -> None:
        seen: dict = {}

        def soniox(**kwargs):
            seen.update(kwargs)
            return (
                {
                    "text": "Salam buyurun",
                    "tokens": [
                        {
                            "text": " Salam",
                            "start_ms": 0,
                            "end_ms": 200,
                            "speaker": "1",
                            "confidence": 0.95,
                        },
                        {
                            "text": " buyurun",
                            "start_ms": 200,
                            "end_ms": 500,
                            "speaker": "1",
                            "confidence": 0.94,
                        },
                    ],
                },
                0.1,
            )

        config = self.config()
        config.soniox_api_key = "soniox-secret"
        config.soniox_enabled = True
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                config, soniox_transcriber=soniox
            )
            result = enhancer._soniox_candidate(audio, "pipeline-source")

        self.assertEqual(result["source_id"], "pipeline-source")
        self.assertEqual(result["provider"], "soniox")
        self.assertEqual(result["summary"]["word_count"], 2)
        self.assertIsNone(seen["context"])

    def test_elevenlabs_text_only_candidate_disables_diarization(self) -> None:
        seen: dict = {}

        def elevenlabs(**kwargs):
            seen.update(kwargs)
            return (
                {
                    "text": "Salam buyurun",
                    "language_code": "aze",
                    "words": [
                        {
                            "type": "word",
                            "text": "Salam",
                            "start": 0.0,
                            "end": 0.2,
                        },
                        {
                            "type": "word",
                            "text": "buyurun",
                            "start": 0.2,
                            "end": 0.5,
                        },
                    ],
                },
                0.1,
            )

        config = self.config()
        config.elevenlabs_text_only = True
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            result = ProductionEnsembleEnhancer(
                config, elevenlabs_transcriber=elevenlabs
            )._role_candidate(audio, "pipeline-source")

        self.assertFalse(seen["diarize"])
        self.assertFalse(seen["detect_speaker_roles"])
        self.assertIsNone(seen["diarization_threshold"])
        self.assertFalse(result["capabilities"]["native_roles_returned"])

    def test_production_rover_requires_and_fuses_four_provider_texts(self) -> None:
        def candidate(model: str, text: str) -> dict:
            return {
                "source_id": "same",
                "model": model,
                "transcript": {"text": text, "segments": []},
            }

        text_results = [
            candidate("google/gemini-3.7-flash", "Salam dünya"),
            candidate("google/gemini-3.5-flash", "Salam əziz dünya"),
            candidate("stt-async-v5", "Salam əziz dünya"),
        ]
        scribe_result = candidate("scribe_v2", "Salam əziz dünya")

        result = _production_rover_candidate(
            text_results=[*text_results, scribe_result],
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["transcript"]["text"], "Salam əziz dünya")
        self.assertEqual(len(result["candidate_models"]), 4)
        self.assertIsNone(
            _production_rover_candidate(
                text_results=text_results
            )
        )

    def test_guarded_pairwise_candidate_requires_agreement_and_no_overlap(self) -> None:
        def candidate(model: str, words: list[str]) -> dict:
            return {
                "source_id": "same",
                "model": model,
                "transcript": {
                    "text": " ".join(words),
                    "segments": [
                        {
                            "words": [
                                {
                                    "text": word,
                                    "probability": 0.95,
                                }
                                for word in words
                            ]
                        }
                    ],
                },
            }

        local = candidate("local", ["salam", "sizə", "necə", "kömək", "edim"])
        local["diarization"] = {"overlap_duration_sec": 0.0}
        accepted, gate = _guarded_pairwise_candidate(
            scribe_result=candidate(
                "scribe_v2", ["salam", "sizə", "necə", "kömək", "edim"]
            ),
            soniox_result=candidate(
                "stt-async-v5", ["salam", "sizə", "necə", "kömək", "edim"]
            ),
            local_result=local,
            minimum_agreement=0.85,
        )
        self.assertIsNotNone(accepted)
        self.assertEqual(gate["status"], "accepted")

        local["diarization"]["overlap_duration_sec"] = 0.2
        rejected, gate = _guarded_pairwise_candidate(
            scribe_result=candidate(
                "scribe_v2", ["salam", "sizə", "necə", "kömək", "edim"]
            ),
            soniox_result=candidate(
                "stt-async-v5", ["salam", "sizə", "necə", "kömək", "edim"]
            ),
            local_result=local,
            minimum_agreement=0.85,
        )
        self.assertIsNone(rejected)
        self.assertIn("local_overlap_detected", gate["rejection_reasons"])

    def test_guarded_pairwise_route_survives_openrouter_failure(self) -> None:
        transcript = "Salam buyurun Salam kömək istəyirəm"

        def openrouter_failed(**kwargs):
            raise RuntimeError("OpenRouter HTTP 402 credit required")

        def elevenlabs(**kwargs):
            return (
                {
                    "text": transcript,
                    "language_code": "aze",
                    "words": [
                        {
                            "type": "word",
                            "text": word,
                            "start": index * 0.18,
                            "end": (index + 1) * 0.18,
                            "logprob": -0.05,
                        }
                        for index, word in enumerate(transcript.split())
                    ],
                },
                0.1,
            )

        def soniox(**kwargs):
            return (
                {
                    "text": transcript,
                    "tokens": [
                        {
                            "text": f" {word}",
                            "start_ms": index * 180,
                            "end_ms": (index + 1) * 180,
                            "speaker": "1",
                            "confidence": 0.95,
                        }
                        for index, word in enumerate(transcript.split())
                    ],
                },
                0.1,
            )

        config = ProductionEnsembleConfig(
            openrouter_api_key="openrouter-secret",
            elevenlabs_api_key="elevenlabs-secret",
            soniox_api_key="soniox-secret",
            soniox_enabled=True,
            elevenlabs_text_only=True,
            guarded_pairwise_fallback_enabled=True,
            max_provider_attempts=1,
            retry_backoff_sec=0.0,
        )
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                config,
                audio_chat_transcriber=openrouter_failed,
                stt_transcriber=openrouter_failed,
                elevenlabs_transcriber=elevenlabs,
                soniox_transcriber=soniox,
            )
            with mock.patch.object(
                enhancer, "_run_role_audits", return_value=([], [])
            ):
                result = enhancer(audio, local_result(audio))

        self.assertEqual(result["selected_pass"], "cloud_ensemble")
        self.assertEqual(
            result["ensemble"]["selection"]["selection_status"],
            "guarded_pairwise_cloud_fallback",
        )
        self.assertEqual(result["transcript"]["text"], transcript)
        self.assertEqual(
            result["ensemble"]["selection"]["gate"]["status"], "accepted"
        )
        self.assertEqual(
            result["ensemble"]["measured_route"]["status"], "degraded"
        )

    def test_production_selector_can_correct_four_provider_rover_anchor(self) -> None:
        def candidate(model: str, text: str) -> dict:
            return {
                "source_id": "same",
                "model": model,
                "transcript": {"text": text, "segments": []},
            }

        result = _production_rover_candidate(
            text_results=[
                candidate("google/gemini-3.7-flash", "salam doğru dünya"),
                candidate("google/gemini-3.5-flash", "salam doğru dünya"),
                candidate("stt-async-v5", "salam yanlış dünya"),
                candidate("scribe_v2", "salam yanlış dünya"),
                candidate("google/gemini-3.1-pro-preview", "salam doğru dünya"),
                candidate("google/chirp-3", "salam yanlış dünya"),
            ]
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["transcript"]["text"], "salam doğru dünya")
        self.assertTrue(result["configuration"]["selector_enabled"])
        self.assertFalse(result["configuration"]["selector_gap_insertions"])

    def test_production_numeric_anchor_stays_shadow_only(self) -> None:
        def candidate(model: str, text: str) -> dict:
            return {
                "source_id": "same",
                "model": model,
                "transcript": {"text": text, "segments": []},
            }

        result = _production_rover_candidate(
            text_results=[
                candidate("google/gemini-3.7-flash", "nömrə 055 doğrudur"),
                candidate("google/gemini-3.5-flash", "nömrə 055 doğrudur"),
                candidate("stt-async-v5", "nömrə 051 doğrudur"),
                candidate("scribe_v2", "nömrə 055 doğrudur"),
                candidate("google/gemini-3.1-pro-preview", "nömrə 055 doğrudur"),
                candidate("google/chirp-3", "nömrə 055 doğrudur"),
            ]
        )

        self.assertEqual(result["transcript"]["text"], "nömrə 055 doğrudur")
        self.assertFalse(result["numeric_anchor_shadow"]["selected"])
        self.assertTrue(result["numeric_anchor_shadow"]["changed"])
        self.assertEqual(result["numeric_anchor_shadow"]["text"], "nömrə 051 doğrudur")

    def test_role_transfer_preserves_three_candidate_text_consensus(self) -> None:
        transcript = "Salam buyurun Salam kömək istəyirəm"
        observed_models: list[str] = []

        def audio_chat(**kwargs):
            response = json.dumps(
                {
                    "segments": [
                        {"role": "operator", "text": "Salam buyurun"},
                        {"role": "customer", "text": "Salam kömək istəyirəm"},
                    ]
                }
            )
            return {"usage": {"cost": 0.01}}, response, 0.1

        def soniox(**kwargs):
            words = transcript.split()
            return (
                {
                    "text": transcript,
                    "tokens": [
                        {
                            "text": f" {word}",
                            "start_ms": index * 180,
                            "end_ms": (index + 1) * 180,
                            "speaker": "1" if index < 2 else "2",
                            "confidence": 0.95,
                        }
                        for index, word in enumerate(words)
                    ],
                },
                0.1,
            )

        def elevenlabs(**kwargs):
            return (
                {
                    "text": transcript,
                    "language_code": "aze",
                    "words": [
                        {
                            "type": "word",
                            "text": word,
                            "start": index * 0.18,
                            "end": (index + 1) * 0.18,
                            "speaker_id": "agent" if index < 2 else "customer",
                        }
                        for index, word in enumerate(transcript.split())
                    ],
                },
                0.1,
            )

        def build(*, text_results, role_result, min_confidence):
            observed_models.extend(result["model"] for result in text_results)
            words = [
                {
                    "start": index * 0.18,
                    "end": (index + 1) * 0.18,
                    "text": word,
                    "speaker": "agent" if index < 2 else "customer",
                    "role": "operator" if index < 2 else "customer",
                    "overlap": False,
                }
                for index, word in enumerate("Konsensus mətni saxlanılır".split())
            ]
            hybrid = {
                "source_id": "source-a",
                "model": "azcall/consensus",
                "transcript": {
                    "text": "Konsensus mətni saxlanılır",
                    "segments": [{"start": 0.0, "end": 0.54, "words": words}],
                },
                "selection": {
                    "primary_model": text_results[0]["model"],
                    "selected_models": [result["model"] for result in text_results],
                },
            }
            return {"summary": {"review_region_count": 0}}, hybrid

        def transfer(*, role_aware_result, provider_result, use_word_level_roles):
            self.assertEqual(
                provider_result["transcript"]["text"],
                "Konsensus mətni saxlanılır",
            )
            self.assertTrue(use_word_level_roles)
            return provider_result

        config = ProductionEnsembleConfig(
            openrouter_api_key="openrouter-secret",
            elevenlabs_api_key="elevenlabs-secret",
            soniox_api_key="soniox-secret",
            soniox_enabled=True,
            elevenlabs_text_only=False,
            role_aware_audio_models=(
                "google/gemini-3.7-flash",
                "google/gemini-3.5-flash",
            ),
            rover_enabled=False,
            retry_backoff_sec=0.0,
        )
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                config,
                audio_chat_transcriber=audio_chat,
                elevenlabs_transcriber=elevenlabs,
                soniox_transcriber=soniox,
            )
            with (
                mock.patch(
                    "azcall.production_ensemble.build_ensemble", side_effect=build
                ),
                mock.patch(
                    "azcall.production_ensemble.map_provider_speaker_roles",
                    side_effect=transfer,
                ),
                mock.patch.object(
                    enhancer, "_run_role_audits", return_value=([], [])
                ),
            ):
                result = enhancer(audio, local_result(audio))

        self.assertEqual(
            observed_models,
            [
                "google/gemini-3.7-flash",
                "google/gemini-3.5-flash",
                "stt-async-v5",
            ],
        )
        self.assertEqual(
            result["transcript"]["text"], "Konsensus mətni saxlanılır"
        )
        self.assertEqual(
            result["ensemble"]["selection"]["role_aware_stage"]["strategy"],
            "word_level_role_transfer",
        )

    def test_text_only_scribe_uses_soniox_timing_in_production_rover(self) -> None:
        transcript = "Salam buyurun Salam kömək istəyirəm"
        observed_fusion: dict = {}

        def audio_chat(**kwargs):
            return (
                {"usage": {"cost": 0.01}},
                json.dumps(
                    {
                        "segments": [
                            {"role": "operator", "text": "Salam buyurun"},
                            {
                                "role": "customer",
                                "text": "Salam kömək istəyirəm",
                            },
                        ]
                    }
                ),
                0.1,
            )

        def soniox(**kwargs):
            return (
                {
                    "text": transcript,
                    "tokens": [
                        {
                            "text": f" {word}",
                            "start_ms": index * 180,
                            "end_ms": (index + 1) * 180,
                            "speaker": "1" if index < 2 else "2",
                            "confidence": 0.95,
                        }
                        for index, word in enumerate(transcript.split())
                    ],
                },
                0.1,
            )

        def elevenlabs(**kwargs):
            self.assertFalse(kwargs["diarize"])
            return (
                {
                    "text": transcript,
                    "language_code": "aze",
                    "words": [
                        {
                            "type": "word",
                            "text": word,
                            "start": index * 0.18,
                            "end": (index + 1) * 0.18,
                        }
                        for index, word in enumerate(transcript.split())
                    ],
                },
                0.1,
            )

        from azcall.hybrid_stt import fuse_results as real_fuse_results

        def capture_fusion(**kwargs):
            observed_fusion.update(kwargs)
            return real_fuse_results(**kwargs)

        config = ProductionEnsembleConfig(
            openrouter_api_key="openrouter-secret",
            elevenlabs_api_key="elevenlabs-secret",
            soniox_api_key="soniox-secret",
            soniox_enabled=True,
            elevenlabs_text_only=True,
            retry_backoff_sec=0.0,
        )
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            enhancer = ProductionEnsembleEnhancer(
                config,
                audio_chat_transcriber=audio_chat,
                elevenlabs_transcriber=elevenlabs,
                soniox_transcriber=soniox,
            )
            with (
                mock.patch(
                    "azcall.production_ensemble.fuse_results",
                    side_effect=capture_fusion,
                ),
                mock.patch(
                    "azcall.production_ensemble.map_provider_speaker_roles",
                    side_effect=lambda **kwargs: kwargs["provider_result"],
                ),
                mock.patch.object(
                    enhancer, "_run_role_audits", return_value=([], [])
                ),
            ):
                result = enhancer(audio, local_result(audio))

        self.assertEqual(result["selected_pass"], "cloud_ensemble")
        self.assertEqual(
            result["ensemble"]["selection"]["selection_status"],
            "cross_validated_word_level_rover",
        )
        self.assertEqual(observed_fusion["role_result"]["model"], "stt-async-v5")
        self.assertTrue(observed_fusion["allow_unmapped_timing"])
        self.assertGreater(
            result["ensemble"]["adjudication"]["review_region_count"], 0
        )
        self.assertEqual(
            result["ensemble"]["text_review_regions"][0]["reason"],
            "no_representative_gold_auto_accept_threshold",
        )
        self.assertEqual(
            result["ensemble"]["selection"]["selected_models"],
            [
                "google/gemini-3.7-flash",
                "google/gemini-3.5-flash",
                "stt-async-v5",
                "scribe_v2",
            ],
        )
        self.assertFalse(
            result["ensemble"]["selection"]["numeric_anchor_shadow"]["selected"]
        )
        self.assertFalse(
            result["ensemble"]["selection"]["numeric_anchor_shadow"]["changed"]
        )
        self.assertEqual(result["transcript"]["text"], transcript)

    def test_transient_provider_error_is_retried_once(self) -> None:
        calls = 0

        def transient(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise urllib.error.URLError("temporary")
            return {"usage": {}}, "salam", 0.1

        enhancer = ProductionEnsembleEnhancer(
            self.config(), audio_chat_transcriber=transient
        )
        result = enhancer._audio_chat_candidate(
            Path("input.wav"), "source", 1.0, "google/gemini-3.7-flash"
        )
        self.assertEqual(calls, 2)
        self.assertEqual(result["summary"]["word_count"], 1)

    def test_local_candidate_does_not_expose_model_filesystem_path(self) -> None:
        payload = local_result(Path("input.wav"))
        payload["transcript"]["model"] = "work\\models\\azerbaijani-turbo-ct2"
        candidate = _local_text_candidate(payload)
        self.assertEqual(candidate["model"], "local/azerbaijani-turbo-ct2")

    def test_long_chirp_audio_is_split_below_provider_duration_limit(self) -> None:
        observed_durations: list[float] = []

        def stt_transcriber(**kwargs):
            with wave.open(str(kwargs["audio_path"]), "rb") as chunk:
                duration = chunk.getnframes() / chunk.getframerate()
            observed_durations.append(duration)
            return (
                {
                    "text": f"salam {Path(kwargs['audio_path']).stem}",
                    "usage": {"cost": 0.001},
                },
                0.1,
            )

        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "long.wav"
            with wave.open(str(audio), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(8000)
                output.writeframes(np.zeros(70 * 8000, dtype="<i2").tobytes())
            enhancer = ProductionEnsembleEnhancer(
                self.config(), stt_transcriber=stt_transcriber
            )
            result = enhancer._stt_candidate(
                audio, "source-a", 70.0, "google/chirp-3"
            )

        self.assertGreaterEqual(result["chunking"]["chunk_count"], 2)
        self.assertTrue(observed_durations)
        self.assertLessEqual(max(observed_durations), 50.0)
        self.assertEqual(result["provider"], "openrouter_chunked_stt")

    def test_role_audit_only_failure_can_be_repaired_without_audio_calls(self) -> None:
        payload = local_result(Path("input.wav"))
        payload["selected_pass"] = "cloud_ensemble"
        payload["ensemble"] = {
            "configuration_digest": "old",
            "configuration": {},
            "status": "review_required",
            "provider_failure_count": 1,
            "provider_failures": [
                {"stage": "role_audit", "model": "model-c", "error_type": "RuntimeError"}
            ],
            "selection": {"selected_models": ["model-a", "model-b"]},
            "adjudication": {"review_region_count": 1},
            "reported_cost": 0.1,
            "elapsed_sec": 1.0,
        }

        def forbidden(**kwargs):
            raise AssertionError("audio provider must not be called")

        def role_auditor(*, result, model, **kwargs):
            from azcall.role_audit import _segment_digest

            return {
                "source_id": result["source_id"],
                "segment_digest": _segment_digest(result),
                "model": model,
                "assignments": [
                    {"index": 0, "role": "operator", "confidence": 0.95}
                ],
                "usage": {"cost": 0.001},
            }

        enhancer = ProductionEnsembleEnhancer(
            self.config(),
            audio_chat_transcriber=forbidden,
            stt_transcriber=forbidden,
            elevenlabs_transcriber=forbidden,
            role_auditor=role_auditor,
        )
        repaired = enhancer.repair_role_audits(payload)

        self.assertTrue(_role_audit_repairable(payload))
        self.assertEqual(repaired["ensemble"]["provider_failure_count"], 0)
        self.assertEqual(repaired["ensemble"]["status"], "completed_requires_gold")
        self.assertEqual(repaired["transcript"]["segments"][0]["role"], "operator")

    def test_batch_cache_rejects_degraded_or_different_configuration(self) -> None:
        payload = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "transcript": {"segments": []},
            "ensemble": {
                "configuration_digest": "config-a",
                "provider_failure_count": 0,
            },
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                _cached_result(
                    path,
                    source_id="source-a",
                    expected_configuration_digest="config-a",
                ),
                payload,
            )
            payload["ensemble"]["provider_failure_count"] = 1
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(
                _cached_result(
                    path,
                    source_id="source-a",
                    expected_configuration_digest="config-a",
                )
            )

    def test_batch_cache_rejects_incomplete_required_measured_route(self) -> None:
        payload = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "transcript": {"segments": []},
            "ensemble": {
                "configuration_digest": "config-a",
                "configuration": {"require_measured_route": True},
                "provider_failure_count": 0,
                "measured_route": {"status": "degraded"},
            },
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(_measured_route_complete(payload))
            self.assertIsNone(
                _cached_result(
                    path,
                    source_id="source-a",
                    expected_configuration_digest="config-a",
                )
            )

    def test_batch_cache_accepts_validated_safety_abstention_fallback(self) -> None:
        payload = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "transcript": {"segments": []},
            "ensemble": {
                "configuration_digest": "config-a",
                "configuration": {"require_measured_route": True},
                "provider_failure_count": 1,
                "provider_failures": [
                    {
                        "stage": "role_aware_audio",
                        "model": "google/gemini-3.7-flash",
                        "error_code": "PROVIDER_CONTENT_FILTERED",
                    }
                ],
                "measured_route": {
                    "status": "ready_with_guarded_provider_fallback"
                },
            },
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            self.assertTrue(_measured_route_complete(payload))
            self.assertEqual(
                _cached_result(
                    path,
                    source_id="source-a",
                    expected_configuration_digest="config-a",
                ),
                payload,
            )

    def test_batch_cache_accepts_transport_only_retry_change(self) -> None:
        stored_configuration = {
            "audio_chat_models": ["model-a", "model-b"],
            "min_text_confidence": 0.82,
            "max_provider_attempts": 2,
        }
        payload = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "transcript": {"segments": []},
            "ensemble": {
                "configuration_digest": "old-digest",
                "configuration": stored_configuration,
                "provider_failure_count": 0,
            },
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "call_01.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            cached = _cached_result(
                path,
                source_id="source-a",
                expected_configuration_digest="new-digest",
                expected_configuration={
                    **stored_configuration,
                    "max_provider_attempts": 3,
                },
            )
            changed = _cached_result(
                path,
                source_id="source-a",
                expected_configuration_digest="new-digest",
                expected_configuration={
                    **stored_configuration,
                    "min_text_confidence": 0.9,
                    "max_provider_attempts": 3,
                },
            )

        self.assertEqual(cached, payload)
        self.assertIsNone(changed)

    def test_batch_summary_contains_no_transcript_text(self) -> None:
        payload = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "transcript": {"segments": [{"words": [{"text": "private"}]}]},
            "ensemble": {
                "status": "completed_requires_gold",
                "provider_failure_count": 0,
                "adjudication": {"review_region_count": 1},
                "role_audit": {
                    "unanimous_segment_count": 2,
                    "review_segment_count": 1,
                },
                "reported_cost": 0.1,
                "elapsed_sec": 2.0,
            },
        }
        row = _summary_row("call_01", payload, cached=False)
        self.assertEqual(row["word_count"], 1)
        self.assertNotIn("private", json.dumps(row))

    def test_batch_subset_summary_keeps_existing_manifest_results(self) -> None:
        def result(source_id: str, failures: int) -> dict:
            return {
                "source_id": source_id,
                "selected_pass": "cloud_ensemble",
                "transcript": {"segments": []},
                "ensemble": {
                    "configuration_digest": "config-a",
                    "status": "completed_requires_gold",
                    "provider_failure_count": failures,
                    "adjudication": {},
                    "role_audit": {},
                },
            }

        manifest = [
            {"call_id": "call_01", "source_id": "source-a"},
            {"call_id": "call_02", "source_id": "source-b"},
        ]
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root)
            for call_id, payload in (
                ("call_01", result("source-a", 0)),
                ("call_02", result("source-b", 1)),
            ):
                (output_root / f"{call_id}.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
            rows = _all_summary_rows(
                output_root=output_root,
                manifest_calls=manifest,
                expected_configuration_digest="config-a",
                processed_call_ids={"call_02"},
            )

        self.assertEqual([row["call_id"] for row in rows], ["call_01", "call_02"])
        self.assertTrue(rows[0]["cached"])
        self.assertFalse(rows[1]["cached"])

    def test_production_export_is_private_atomic_and_requires_complete_calls(self) -> None:
        configuration = {
            "audio_chat_models": ["model-a", "model-b"],
            "max_provider_attempts": 3,
        }
        result = {
            "source_id": "source-a",
            "selected_pass": "cloud_ensemble",
            "audio": {"path": "private-source.wav"},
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
            "ensemble": {
                "configuration_digest": "config-a",
                "configuration": configuration,
                "status": "completed_requires_gold",
                "provider_failure_count": 0,
                "selection": {
                    "primary_model": "model-a",
                    "selected_models": ["model-a", "model-b"],
                    "excluded_models": [],
                },
                "adjudication": {"review_region_count": 2},
                "alignment": {"sequence_match_ratio": 0.9},
                "role_audit": {
                    "unanimous_segment_count": 1,
                    "review_segment_count": 0,
                },
                "accuracy_status": "awaiting_adjudicated_human_gold",
            },
        }
        manifest = {
            "private": True,
            "model_names": ["local", "Production old"],
            "calls": [
                {
                    "call_id": "call_01",
                    "source_id": "source-a",
                    "prediction_files": {
                        "Production old": (
                            "predictions/production-ensemble-v1/call_01.json"
                        )
                    },
                    "candidates": {"Production old": []},
                    "candidate_role_identity": {"Production old": {}},
                    "candidate_metadata": {"Production old": {}},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as root:
            packet = Path(root) / "packet"
            output = Path(root) / "output"
            (packet / "predictions").mkdir(parents=True)
            output.mkdir()
            (packet / "tasks.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            (output / "call_01.json").write_text(
                json.dumps(result), encoding="utf-8"
            )
            exported = _export_results_to_packet(
                packet=packet,
                output_root=output,
                manifest=manifest,
                expected_configuration_digest="config-a",
                expected_configuration=configuration,
                label="Production",
            )
            saved = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
            prediction = json.loads(
                (packet / "predictions" / "production-ensemble-config-a" / "call_01.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(exported["call_count"], 1)
        self.assertEqual(saved["model_names"][-1], "Production")
        self.assertNotIn("Production old", saved["model_names"])
        self.assertNotIn(
            "Production old", saved["calls"][0]["prediction_files"]
        )
        self.assertEqual(
            saved["calls"][0]["prediction_files"]["Production"],
            "predictions/production-ensemble-config-a/call_01.json",
        )
        self.assertEqual(saved["calls"][0]["candidates"]["Production"][0]["role"], "operator")
        self.assertEqual(prediction["audio"]["path"], "packet://call_01")

    def test_final_result_applies_guarded_sortformer_without_changing_text_or_roles(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            local = local_result(audio)
            hybrid = json.loads(json.dumps(local))
            hybrid["role_audit"] = {
                "segment_count": 1,
                "resolved_segment_count": 1,
            }
            config = self.config()
            config.sortformer_enabled = True
            result = ProductionEnsembleEnhancer(
                config,
                sortformer_diarizer=lambda _path: {},
            )._final_result(
                local_result=local,
                hybrid=hybrid,
                selection={"selected_models": ["test"]},
                adjudication={},
                cloud_text_results=[],
                chunked_text_result=None,
                role_aware_results=[],
                role_result={"summary": {}},
                role_audits=[],
                context_role_audits=[],
                guard_findings=[],
                failures=[],
                measured_route={"status": "ready"},
                elapsed_sec=0.1,
                duration_sec=1.0,
                sortformer_candidate={
                    "model": "nvidia/test",
                    "inference_sec": 0.03,
                    "diarization": {
                        "turns": [
                            {
                                "start": 0.0,
                                "end": 0.55,
                                "speaker": "speaker_0",
                            },
                            {
                                "start": 0.45,
                                "end": 1.0,
                                "speaker": "speaker_1",
                            },
                        ],
                        "overlap_intervals": [[0.45, 0.55]],
                    },
                },
            )

        self.assertEqual(
            result["transcript"]["text"], local["transcript"]["text"]
        )
        words = [
            word
            for segment in result["transcript"]["segments"]
            for word in segment["words"]
        ]
        self.assertEqual(
            [word["role"] for word in words],
            ["operator", "operator", "customer", "customer", "customer"],
        )
        self.assertEqual(
            result["ensemble"]["diarization_enhancement"]["selected"],
            "sortformer",
        )
        self.assertEqual(
            result["diarization"]["strategy"],
            "guarded_nvidia_streaming_sortformer_4spk_v2_1",
        )

    def test_final_sortformer_ids_recover_complete_four_source_role_map(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "input.wav"
            write_test_wav(audio)
            local = local_result(audio)
            hybrid = json.loads(json.dumps(local))
            source_words = hybrid["transcript"]["segments"][0]["words"]
            hybrid["transcript"]["segments"] = [
                {
                    "start": 0.0,
                    "end": 0.4,
                    "speaker": "provider-a",
                    "role": "unknown",
                    "text": "Salam buyurun",
                    "words": [
                        {**word, "role": "unknown"}
                        for word in source_words[:2]
                    ],
                    "role_audit": {
                        "provider_role": "operator",
                        "votes": {"operator": 3},
                    },
                },
                {
                    "start": 0.5,
                    "end": 1.0,
                    "speaker": "provider-b",
                    "role": "unknown",
                    "text": "Salam kömək istəyirəm",
                    "words": [
                        {**word, "role": "unknown"}
                        for word in source_words[2:]
                    ],
                    "role_audit": {
                        "provider_role": "customer",
                        "votes": {"customer": 3},
                    },
                },
            ]
            hybrid["role_mapping"] = {}
            hybrid["role_identity"] = {
                "verified": False,
                "role_review_segment_count": 2,
            }
            hybrid["role_audit"] = {
                "model_count": 3,
                "segment_count": 2,
                "resolved_segment_count": 0,
                "review_segment_count": 2,
            }
            config = self.config()
            config.sortformer_enabled = True
            result = ProductionEnsembleEnhancer(
                config,
                sortformer_diarizer=lambda _path: {},
            )._final_result(
                local_result=local,
                hybrid=hybrid,
                selection={"selected_models": ["test"]},
                adjudication={},
                cloud_text_results=[],
                chunked_text_result=None,
                role_aware_results=[],
                role_result={"summary": {}},
                role_audits=[],
                context_role_audits=[],
                guard_findings=[],
                failures=[],
                measured_route={"status": "ready"},
                elapsed_sec=0.1,
                duration_sec=1.0,
                sortformer_candidate={
                    "model": "nvidia/test",
                    "inference_sec": 0.03,
                    "diarization": {
                        "turns": [
                            {"start": 0.0, "end": 0.45, "speaker": "speaker_0"},
                            {"start": 0.45, "end": 1.0, "speaker": "speaker_1"},
                        ],
                        "overlap_intervals": [],
                    },
                },
            )

        self.assertEqual(
            result["role_mapping"],
            {"speaker_0": "operator", "speaker_1": "customer"},
        )
        self.assertEqual(
            [segment["role"] for segment in result["transcript"]["segments"]],
            ["operator", "customer"],
        )
        self.assertEqual(
            result["ensemble"]["role_audit"][
                "global_speaker_resolved_segment_count"
            ],
            2,
        )


if __name__ == "__main__":
    unittest.main()
