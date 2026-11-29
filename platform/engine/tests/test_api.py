from __future__ import annotations

import io
import base64
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from azcall.api import ApiSettings, create_app
from azcall.jobstore import JobStore
from azcall.models import (
    AudioProfile,
    DiarizationResult,
    PipelineResult,
    QualityReport,
    SpeakerTurn,
    TranscriptPass,
    TranscriptSegment,
    Word,
)
from azcall.processor import JobProcessor
from azcall.production_ensemble import ProductionEnsembleConfig
from azcall.result_vault import MAGIC, ResultVault, TenantKeyring
from azcall.voiceprint_store import VoiceprintStore


TEST_RESULT_KEY = bytes(range(32))


def test_keyrings() -> dict[str, TenantKeyring]:
    return {
        tenant: TenantKeyring(active="v1", keys={"v1": TEST_RESULT_KEY})
        for tenant in ("tenant-a", "tenant-b")
    }


class FakePipeline:
    voiceprint_model_id = "test-embedding-model"

    def __init__(self) -> None:
        self.last_operator_channel: int | None = None
        self.last_voiceprint: np.ndarray | None = None

    def process(
        self,
        input_path: Path,
        operator_name: str | None = None,
        operator_voiceprint: np.ndarray | None = None,
        operator_channel: int | None = None,
    ) -> PipelineResult:
        self.last_operator_channel = operator_channel
        self.last_voiceprint = operator_voiceprint
        word = Word(0.0, 0.4, " Salam", 0.95, speaker=0, role="operator")
        transcript = TranscriptPass(
            "primary",
            "fake",
            "az",
            1.0,
            1.0,
            0.8,
            0.01,
            [TranscriptSegment(0.0, 0.4, "Salam", words=[word])],
        )
        return PipelineResult(
            pipeline_version="test",
            source_id="source",
            operator_name=operator_name,
            audio=AudioProfile(
                str(input_path), 1, 8000, 16, 1.0, -3.0, -20.0, 0.0,
                0.8, 80.0, -20.0, -60.0, 40.0, "pcm_s16le", "wav",
            ),
            diarization=DiarizationResult(
                8000, [SpeakerTurn(0.0, 0.8, 0)], {0: 0.8}, [], 0.0
            ),
            selected_pass="primary",
            transcript=transcript,
            quality=QualityReport("accepted", 0.95, {}, []),
            role_mapping={0: "operator"},
            role_confidence=0.9,
            attempts=[],
        )


def wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        signal = (np.sin(2 * np.pi * 240 * np.arange(8000) / 8000) * 7000).astype(
            "<i2"
        )
        wav.writeframes(signal.tobytes())
    return output.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        settings = ApiSettings(
            storage_dir=Path(self.temp.name),
            tenant_keys={"tenant-a": "secret-a", "tenant-b": "secret-b"},
            tenant_pii_keys={"tenant-a": "pii-secret-a"},
            tenant_data_keyrings=test_keyrings(),
            max_upload_bytes=2 * 1024 * 1024,
            retain_audio=False,
            inline_processing=True,
        )
        self.client = TestClient(
            create_app(settings, pipeline_factory=lambda: FakePipeline())
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_health_does_not_require_authentication(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertEqual(response.json()["processing_mode"], "inline")

    def test_health_reports_separate_worker_cloud_capability(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            settings = ApiSettings(
                storage_dir=Path(temp.name),
                tenant_keys={"tenant-a": "secret-a"},
                tenant_data_keyrings={"tenant-a": test_keyrings()["tenant-a"]},
                inline_processing=False,
                worker_cloud_ensemble_enabled=True,
            )
            client = TestClient(create_app(settings))
            health = client.get("/health").json()
            self.assertTrue(health["cloud_ensemble_enabled"])
            self.assertEqual(health["processing_mode"], "worker")
        finally:
            temp.cleanup()

    def test_inline_api_wires_configured_cloud_ensemble_enhancer(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            def enhance(_path, result):
                return {**result, "ensemble": {"status": "test-combined"}}

            settings = ApiSettings(
                storage_dir=Path(temp.name),
                tenant_keys={"tenant-a": "secret-a"},
                tenant_data_keyrings={"tenant-a": test_keyrings()["tenant-a"]},
                inline_processing=True,
                ensemble_config=ProductionEnsembleConfig(
                    openrouter_api_key="openrouter-secret",
                    elevenlabs_api_key="elevenlabs-secret",
                ),
            )
            with mock.patch(
                "azcall.api.ProductionEnsembleEnhancer", return_value=enhance
            ):
                client = TestClient(
                    create_app(settings, pipeline_factory=lambda: FakePipeline())
                )
                self.assertTrue(client.get("/health").json()["cloud_ensemble_enabled"])
                response = client.post(
                    "/v1/jobs",
                    headers={"X-API-Key": "secret-a"},
                    files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
                )
                result = client.get(
                    f"/v1/jobs/{response.json()['id']}/result",
                    headers={"X-API-Key": "secret-a"},
                )
            self.assertEqual(result.json()["ensemble"]["status"], "test-combined")
        finally:
            temp.cleanup()

    def test_environment_requires_and_parses_tenant_result_keys(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"AZCALL_TENANT_KEYS_JSON": '{"tenant-a":"secret-a"}'},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "DATA_KEYS"):
                ApiSettings.from_env()
        encoded = base64.b64encode(TEST_RESULT_KEY).decode("ascii")
        keyrings = {
            "tenant-a": {"active": "v1", "keys": {"v1": encoded}}
        }
        with mock.patch.dict(
            "os.environ",
            {
                "AZCALL_TENANT_KEYS_JSON": '{"tenant-a":"secret-a"}',
                "AZCALL_TENANT_DATA_KEYS_JSON": json.dumps(keyrings),
            },
            clear=True,
        ):
            settings = ApiSettings.from_env()
        self.assertEqual(settings.tenant_data_keyrings["tenant-a"].active, "v1")

    def test_upload_process_result_and_audio_cleanup(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("caller-phone.wav", wav_bytes(), "audio/wav")},
            data={"operator_name": "Test Operator"},
        )
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["id"]
        status = self.client.get(
            f"/v1/jobs/{job_id}", headers={"X-API-Key": "secret-a"}
        )
        self.assertEqual(status.json()["status"], "succeeded")
        result = self.client.get(
            f"/v1/jobs/{job_id}/result", headers={"X-API-Key": "secret-a"}
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["audio"]["path"], f"job://{job_id}")
        self.assertIsNone(result.json()["operator_name"])
        self.assertNotIn("words", result.json()["transcript"]["segments"][0])
        self.assertEqual(
            result.json()["transcript"]["dialogue_turns"][0]["role"], "operator"
        )
        self.assertNotIn("caller-phone", result.text)
        incoming = Path(self.temp.name) / "incoming" / f"{job_id}.audio"
        self.assertFalse(incoming.exists())
        stored = JobStore(Path(self.temp.name) / "jobs.sqlite3").get(
            job_id, "tenant-a"
        )
        encrypted = Path(stored.result_path).read_bytes()
        self.assertTrue(encrypted.startswith(MAGIC))
        self.assertNotIn(b"Test Operator", encrypted)

    def test_operator_channel_is_persisted_and_reaches_pipeline(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            storage_dir = Path(temp.name)
            pipeline = FakePipeline()
            client = TestClient(
                create_app(
                    ApiSettings(
                        storage_dir=storage_dir,
                        tenant_keys={"tenant-a": "secret-a"},
                        tenant_data_keyrings={
                            "tenant-a": test_keyrings()["tenant-a"]
                        },
                        inline_processing=True,
                    ),
                    pipeline_factory=lambda: pipeline,
                )
            )
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
                data={"operator_channel": "1"},
            )
            record = JobStore(storage_dir / "jobs.sqlite3").get(
                response.json()["id"], "tenant-a"
            )
        finally:
            temp.cleanup()
        self.assertEqual(record.operator_channel, 1)
        self.assertEqual(pipeline.last_operator_channel, 1)

    def test_registered_operator_voiceprint_reaches_pipeline_in_memory(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            storage_dir = Path(temp.name)
            keyrings = {"tenant-a": test_keyrings()["tenant-a"]}
            VoiceprintStore(storage_dir / "voiceprints", keyrings).write(
                tenant_id="tenant-a",
                operator_id="agent-01",
                embedding=np.array([3.0, 4.0], dtype=np.float32),
                model_id=FakePipeline.voiceprint_model_id,
                enrollment_speech_sec=8.0,
                consent_reference="consent-ticket-1",
            )
            pipeline = FakePipeline()
            client = TestClient(
                create_app(
                    ApiSettings(
                        storage_dir=storage_dir,
                        tenant_keys={"tenant-a": "secret-a"},
                        tenant_data_keyrings=keyrings,
                        inline_processing=True,
                    ),
                    pipeline_factory=lambda: pipeline,
                )
            )
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
                data={"operator_id": "agent-01"},
            )
            record = JobStore(storage_dir / "jobs.sqlite3").get(
                response.json()["id"], "tenant-a"
            )
        finally:
            temp.cleanup()
        self.assertEqual(record.operator_id, "agent-01")
        self.assertIsNotNone(pipeline.last_voiceprint)
        np.testing.assert_allclose(pipeline.last_voiceprint, [0.6, 0.8])

    def test_voiceprint_from_an_incompatible_model_fails_closed(self) -> None:
        VoiceprintStore(
            Path(self.temp.name) / "voiceprints", test_keyrings()
        ).write(
            tenant_id="tenant-a",
            operator_id="agent-01",
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            model_id="different-embedding-model",
            enrollment_speech_sec=8.0,
            consent_reference="consent-ticket-1",
        )
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            data={"operator_id": "agent-01"},
        )
        status = self.client.get(
            f"/v1/jobs/{response.json()['id']}",
            headers={"X-API-Key": "secret-a"},
        )
        self.assertEqual(status.json()["status"], "failed")
        self.assertEqual(
            status.json()["error_code"],
            "OPERATOR_VOICEPRINT_MODEL_MISMATCH",
        )

    def test_unknown_operator_voiceprint_is_rejected_before_upload(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            data={"operator_id": "missing-agent"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(list((Path(self.temp.name) / "incoming").glob("*.audio")), [])

    def test_operator_channel_and_voiceprint_are_mutually_exclusive(self) -> None:
        VoiceprintStore(
            Path(self.temp.name) / "voiceprints", test_keyrings()
        ).write(
            tenant_id="tenant-a",
            operator_id="agent-01",
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            model_id=FakePipeline.voiceprint_model_id,
            enrollment_speech_sec=8.0,
            consent_reference="consent-ticket-1",
        )
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            data={"operator_id": "agent-01", "operator_channel": "0"},
        )
        self.assertEqual(response.status_code, 400)

    def test_tenant_cannot_read_another_tenants_job(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        job_id = response.json()["id"]
        forbidden = self.client.get(
            f"/v1/jobs/{job_id}", headers={"X-API-Key": "secret-b"}
        )
        self.assertEqual(forbidden.status_code, 404)

    def test_idempotency_key_returns_the_same_tenant_job(self) -> None:
        headers = {
            "X-API-Key": "secret-a",
            "X-Idempotency-Key": "pbx-call-0001",
        }
        first = self.client.post(
            "/v1/jobs",
            headers=headers,
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        second = self.client.post(
            "/v1/jobs",
            headers=headers,
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        self.assertEqual(first.json()["id"], second.json()["id"])

    def test_idempotency_key_is_scoped_to_tenant(self) -> None:
        first = self.client.post(
            "/v1/jobs",
            headers={
                "X-API-Key": "secret-a",
                "X-Idempotency-Key": "shared-pbx-id",
            },
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        second = self.client.post(
            "/v1/jobs",
            headers={
                "X-API-Key": "secret-b",
                "X-Idempotency-Key": "shared-pbx-id",
            },
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        self.assertNotEqual(first.json()["id"], second.json()["id"])

    def test_invalid_audio_is_rejected_without_pipeline_execution(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("malware.exe", b"not audio", "application/octet-stream")},
        )
        self.assertEqual(response.status_code, 415)

    def test_unexpected_intake_failure_cleans_up_audio(self) -> None:
        with mock.patch("azcall.api.decode_audio", side_effect=OSError("disk failure")):
            client = TestClient(self.client.app, raise_server_exceptions=False)
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(list((Path(self.temp.name) / "incoming").glob("*.audio")), [])

    def test_missing_api_key_is_rejected(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        self.assertEqual(response.status_code, 401)

    def test_raw_result_requires_separate_pii_scope_key(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            data={"operator_name": "Private Operator"},
        )
        job_id = response.json()["id"]
        denied = self.client.get(
            f"/v1/jobs/{job_id}/result?include_pii=true",
            headers={"X-API-Key": "secret-a"},
        )
        self.assertEqual(denied.status_code, 403)
        allowed = self.client.get(
            f"/v1/jobs/{job_id}/result?include_pii=true",
            headers={
                "X-API-Key": "secret-a",
                "X-PII-API-Key": "pii-secret-a",
            },
        )
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["operator_name"], "Private Operator")
        self.assertIn("words", allowed.json()["transcript"]["segments"][0])

    def test_tampered_encrypted_result_is_not_returned(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        job_id = response.json()["id"]
        stored = JobStore(Path(self.temp.name) / "jobs.sqlite3").get(
            job_id, "tenant-a"
        )
        path = Path(stored.result_path)
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        result = self.client.get(
            f"/v1/jobs/{job_id}/result", headers={"X-API-Key": "secret-a"}
        )
        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.json()["detail"], "Result storage is inconsistent")

    def test_result_path_outside_tenant_result_directory_is_rejected(self) -> None:
        response = self.client.post(
            "/v1/jobs",
            headers={"X-API-Key": "secret-a"},
            files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
        )
        job_id = response.json()["id"]
        store = JobStore(Path(self.temp.name) / "jobs.sqlite3")
        stored = store.get(job_id, "tenant-a")
        outside = Path(self.temp.name) / "outside.azr"
        outside.write_bytes(Path(stored.result_path).read_bytes())
        store.update(
            job_id,
            "tenant-a",
            "succeeded",
            result_path=str(outside),
        )
        result = self.client.get(
            f"/v1/jobs/{job_id}/result", headers={"X-API-Key": "secret-a"}
        )
        self.assertEqual(result.status_code, 500)

    def test_app_refuses_plaintext_result_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "encryption keys"):
                create_app(
                    ApiSettings(
                        storage_dir=Path(directory),
                        tenant_keys={"tenant-a": "secret-a"},
                    )
                )

    def test_upload_size_limit_is_enforced(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            client = TestClient(
                create_app(
                    ApiSettings(
                        storage_dir=Path(temp.name),
                        tenant_keys={"tenant-a": "secret-a"},
                        tenant_data_keyrings={"tenant-a": test_keyrings()["tenant-a"]},
                        max_upload_bytes=32,
                        inline_processing=True,
                    ),
                    pipeline_factory=lambda: FakePipeline(),
                )
            )
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            )
            self.assertEqual(response.status_code, 413)
        finally:
            temp.cleanup()

    def test_audio_duration_limit_is_enforced(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            client = TestClient(
                create_app(
                    ApiSettings(
                        storage_dir=Path(temp.name),
                        tenant_keys={"tenant-a": "secret-a"},
                        tenant_data_keyrings={"tenant-a": test_keyrings()["tenant-a"]},
                        max_duration_sec=0.1,
                        inline_processing=True,
                    ),
                    pipeline_factory=lambda: FakePipeline(),
                )
            )
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            )
            self.assertEqual(response.status_code, 413)
        finally:
            temp.cleanup()

    def test_default_api_queues_for_a_separate_durable_worker(self) -> None:
        temp = tempfile.TemporaryDirectory()
        try:
            storage_dir = Path(temp.name)
            client = TestClient(
                create_app(
                    ApiSettings(
                        storage_dir=storage_dir,
                        tenant_keys={"tenant-a": "secret-a"},
                        tenant_data_keyrings={"tenant-a": test_keyrings()["tenant-a"]},
                    )
                )
            )
            response = client.post(
                "/v1/jobs",
                headers={"X-API-Key": "secret-a"},
                files={"audio": ("call.wav", wav_bytes(), "audio/wav")},
            )
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["status"], "queued")
            store = JobStore(storage_dir / "jobs.sqlite3")
            record = store.claim_next()
            self.assertIsNotNone(record)
            self.assertEqual(record.status, "processing")
            self.assertEqual(store.requeue_interrupted(), 1)
            record = store.claim_next()
            self.assertIsNotNone(record)
            JobProcessor(
                store,
                storage_dir / "results",
                lambda: FakePipeline(),
                ResultVault(test_keyrings()),
                retain_audio=False,
            ).process(record)
            final = client.get(
                f"/v1/jobs/{record.id}", headers={"X-API-Key": "secret-a"}
            )
            self.assertEqual(final.json()["status"], "succeeded")
        finally:
            temp.cleanup()


if __name__ == "__main__":
    unittest.main()
