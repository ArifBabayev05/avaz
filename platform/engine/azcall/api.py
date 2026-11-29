from __future__ import annotations

import hmac
import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .audio import decode_audio
from .jobstore import JobRecord, JobStore
from .pipeline import PIPELINE_VERSION, AzCallPipeline, PipelineConfig
from .pii import public_redacted_result
from .processor import JobProcessor
from .production_ensemble import (
    ProductionEnsembleConfig,
    ProductionEnsembleEnhancer,
    production_ensemble_config_from_env,
)
from .result_vault import ResultVault, TenantKeyring, parse_tenant_keyrings
from .voiceprint_store import VoiceprintStore, validate_operator_id


@dataclass(slots=True)
class ApiSettings:
    storage_dir: Path
    tenant_keys: dict[str, str]
    tenant_pii_keys: dict[str, str] | None = None
    tenant_data_keyrings: dict[str, TenantKeyring] | None = None
    pipeline_config: PipelineConfig | None = None
    max_upload_bytes: int = 250 * 1024 * 1024
    max_duration_sec: float = 4 * 60 * 60
    retain_audio: bool = False
    inline_processing: bool = False
    allow_plaintext_result_write: bool = False
    allow_legacy_plaintext_result_read: bool = False
    ensemble_config: ProductionEnsembleConfig | None = None
    worker_cloud_ensemble_enabled: bool = False

    @classmethod
    def from_env(cls) -> "ApiSettings":
        try:
            tenant_keys = json.loads(
                os.environ.get("AZCALL_TENANT_KEYS_JSON", "{}")
            )
            tenant_pii_keys = json.loads(
                os.environ.get("AZCALL_TENANT_PII_KEYS_JSON", "{}")
            )
        except json.JSONDecodeError as error:
            raise RuntimeError("Tenant API key JSON is invalid") from error
        if not isinstance(tenant_keys, dict) or not tenant_keys:
            raise RuntimeError("AZCALL_TENANT_KEYS_JSON must contain at least one tenant key")
        if not isinstance(tenant_pii_keys, dict):
            raise RuntimeError("AZCALL_TENANT_PII_KEYS_JSON must be an object")
        raw_data_keys = os.environ.get("AZCALL_TENANT_DATA_KEYS_JSON")
        if not raw_data_keys:
            raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is required")
        try:
            tenant_data_keyrings = parse_tenant_keyrings(
                raw_data_keys,
                required_tenants={str(tenant) for tenant in tenant_keys},
            )
        except ValueError as error:
            raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is invalid") from error
        inline_processing = (
            os.environ.get("AZCALL_INLINE_PROCESSING", "false").lower() == "true"
        )
        segmentation = os.environ.get("AZCALL_SEGMENTATION_MODEL")
        embedding = os.environ.get("AZCALL_EMBEDDING_MODEL")
        pipeline_config = None
        if inline_processing:
            if not segmentation or not embedding:
                raise RuntimeError("Local diarization model paths are required")
            pipeline_config = PipelineConfig(
                segmentation_model=segmentation,
                embedding_model=embedding,
                whisper_model=os.environ.get("AZCALL_WHISPER_MODEL", "turbo"),
                fallback_whisper_model=os.environ.get(
                    "AZCALL_FALLBACK_WHISPER_MODEL"
                ),
                device=os.environ.get("AZCALL_DEVICE", "cpu"),
                compute_type=os.environ.get("AZCALL_COMPUTE_TYPE", "int8"),
                resampler=os.environ.get("AZCALL_RESAMPLER", "linear"),
                enable_selective_repair=os.environ.get(
                    "AZCALL_ENABLE_SELECTIVE_REPAIR", "false"
                ).lower()
                == "true",
                require_verified_roles=os.environ.get(
                    "AZCALL_REQUIRE_VERIFIED_ROLES", "true"
                ).lower()
                == "true",
                overlap_probability_threshold=(
                    float(
                        os.environ.get(
                            "AZCALL_OVERLAP_PROBABILITY_THRESHOLD", "0.2"
                        )
                    )
                    if os.environ.get(
                        "AZCALL_OVERLAP_DETECTOR_ENABLED", "false"
                    ).lower()
                    == "true"
                    else None
                ),
            )
        return cls(
            storage_dir=Path(os.environ.get("AZCALL_STORAGE_DIR", "./azcall-data")),
            tenant_keys={str(key): str(value) for key, value in tenant_keys.items()},
            tenant_pii_keys={
                str(key): str(value) for key, value in tenant_pii_keys.items()
            },
            tenant_data_keyrings=tenant_data_keyrings,
            pipeline_config=pipeline_config,
            max_upload_bytes=int(
                os.environ.get("AZCALL_MAX_UPLOAD_BYTES", 250 * 1024 * 1024)
            ),
            max_duration_sec=float(
                os.environ.get("AZCALL_MAX_DURATION_SEC", 4 * 60 * 60)
            ),
            retain_audio=os.environ.get("AZCALL_RETAIN_AUDIO", "false").lower()
            == "true",
            inline_processing=inline_processing,
            allow_plaintext_result_write=False,
            allow_legacy_plaintext_result_read=os.environ.get(
                "AZCALL_ALLOW_LEGACY_PLAINTEXT_RESULTS", "false"
            ).lower()
            == "true",
            ensemble_config=production_ensemble_config_from_env(),
            worker_cloud_ensemble_enabled=os.environ.get(
                "AZCALL_WORKER_CLOUD_ENSEMBLE_ENABLED", "false"
            ).lower()
            == "true",
        )


def public_job(record: JobRecord) -> dict:
    response = {
        "id": record.id,
        # Upload validation is an internal pre-queue state. Present it as
        # queued to idempotent callers without letting a worker claim it.
        "status": "queued" if record.status == "intake" else record.status,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }
    if record.error_code:
        response["error_code"] = record.error_code
    if record.status == "succeeded":
        response["result_url"] = f"/v1/jobs/{record.id}/result"
    return response


IDEMPOTENCY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def idempotency_digest(tenant_id: str, key: str) -> str:
    return hashlib.sha256(f"{tenant_id}\0{key}".encode("utf-8")).hexdigest()


def create_app(
    settings: ApiSettings,
    pipeline_factory: Callable[[], AzCallPipeline] | None = None,
) -> FastAPI:
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    incoming_dir = settings.storage_dir / "incoming"
    results_dir = settings.storage_dir / "results"
    incoming_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    store = JobStore(settings.storage_dir / "jobs.sqlite3")
    keyrings = settings.tenant_data_keyrings or {}
    missing_keyrings = set(settings.tenant_keys) - set(keyrings)
    if missing_keyrings and not settings.allow_plaintext_result_write:
        raise RuntimeError("Result encryption keys are required for every tenant")
    result_vault = ResultVault(
        keyrings,
        allow_plaintext_write=settings.allow_plaintext_result_write,
        allow_legacy_plaintext_read=settings.allow_legacy_plaintext_result_read,
    )
    voiceprint_store = VoiceprintStore(
        settings.storage_dir / "voiceprints",
        keyrings,
    )
    if pipeline_factory is None and settings.pipeline_config is not None:
        pipeline_factory = lambda: AzCallPipeline(settings.pipeline_config)  # type: ignore[arg-type]
    processor = (
        JobProcessor(
            store,
            results_dir,
            pipeline_factory,
            result_vault,
            retain_audio=settings.retain_audio,
            voiceprint_store=voiceprint_store,
            result_enhancer=(
                ProductionEnsembleEnhancer(settings.ensemble_config)
                if settings.ensemble_config is not None
                else None
            ),
        )
        if pipeline_factory is not None
        else None
    )

    def authenticate(
        x_api_key: str | None = Header(default=None, alias="X-API-Key")
    ) -> str:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="API key is required")
        for tenant_id, expected_key in settings.tenant_keys.items():
            if hmac.compare_digest(x_api_key, expected_key):
                return tenant_id
        raise HTTPException(status_code=401, detail="Invalid API key")

    app = FastAPI(
        title="AzCall Intelligence API",
        version=PIPELINE_VERSION,
        docs_url="/docs",
        redoc_url=None,
    )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "pipeline_version": PIPELINE_VERSION,
            # In the normal deployment the API only queues jobs and intentionally
            # does not hold provider credentials. Report the worker capability
            # passed by the deployment instead of incorrectly showing `false`.
            "cloud_ensemble_enabled": (
                settings.ensemble_config is not None
                or settings.worker_cloud_ensemble_enabled
            ),
            "processing_mode": (
                "inline" if settings.inline_processing else "worker"
            ),
        }

    @app.post("/v1/jobs", status_code=202)
    async def create_job(
        background_tasks: BackgroundTasks,
        audio: UploadFile = File(...),
        operator_name: str | None = Form(default=None, max_length=120),
        operator_id: str | None = Form(default=None, max_length=64),
        operator_channel: int | None = Form(default=None, ge=0, le=1),
        x_idempotency_key: str | None = Header(
            default=None, alias="X-Idempotency-Key"
        ),
        tenant_id: str = Depends(authenticate),
    ) -> JSONResponse:
        if operator_id is not None:
            try:
                operator_id = validate_operator_id(operator_id)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            if not voiceprint_store.exists(tenant_id, operator_id):
                raise HTTPException(
                    status_code=422,
                    detail="Registered operator voiceprint was not found",
                )
        if operator_id is not None and operator_channel is not None:
            raise HTTPException(
                status_code=400,
                detail="Use either operator_id or operator_channel, not both",
            )
        digest = None
        if x_idempotency_key is not None:
            if not IDEMPOTENCY_PATTERN.fullmatch(x_idempotency_key):
                raise HTTPException(status_code=400, detail="Invalid idempotency key")
            digest = idempotency_digest(tenant_id, x_idempotency_key)
            existing = store.get_by_idempotency(tenant_id, digest)
            if existing is not None:
                return JSONResponse(public_job(existing), status_code=202)
        placeholder_path = incoming_dir / "pending"
        try:
            record = store.create(
                tenant_id,
                str(placeholder_path),
                operator_name,
                idempotency_key=digest,
                operator_id=operator_id,
                operator_channel=operator_channel,
                initial_status="intake",
            )
        except sqlite3.IntegrityError as error:
            if digest is None:
                raise
            existing = store.get_by_idempotency(tenant_id, digest)
            if existing is None:
                raise error
            return JSONResponse(public_job(existing), status_code=202)
        input_path = incoming_dir / f"{record.id}.audio"
        size = 0
        try:
            with input_path.open("wb") as output:
                while chunk := await audio.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Audio file is too large")
                    output.write(chunk)
            decoded = decode_audio(input_path)
            duration_sec = decoded.samples.shape[0] / decoded.sample_rate
            if duration_sec > settings.max_duration_sec:
                raise HTTPException(status_code=413, detail="Audio duration is too long")
        except HTTPException as error:
            input_path.unlink(missing_ok=True)
            error_code = (
                "UPLOAD_TOO_LARGE"
                if error.detail == "Audio file is too large"
                else "AUDIO_TOO_LONG"
            )
            store.update(record.id, tenant_id, "failed", error_code=error_code)
            raise
        except ValueError as error:
            input_path.unlink(missing_ok=True)
            store.update(record.id, tenant_id, "failed", error_code="INVALID_AUDIO")
            raise HTTPException(status_code=415, detail="Unsupported or invalid audio") from error
        except Exception as error:
            input_path.unlink(missing_ok=True)
            store.update(record.id, tenant_id, "failed", error_code="UPLOAD_PROCESSING_ERROR")
            raise HTTPException(status_code=500, detail="Audio intake failed") from error

        store.queue_input(record.id, tenant_id, str(input_path))
        if settings.inline_processing:
            if processor is None:
                raise HTTPException(status_code=503, detail="Processing worker unavailable")
            background_tasks.add_task(
                processor.process, store.get(record.id, tenant_id)
            )
        return JSONResponse(public_job(store.get(record.id, tenant_id)), status_code=202)

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, tenant_id: str = Depends(authenticate)) -> dict:
        try:
            return public_job(store.get(job_id, tenant_id))
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Job not found") from error

    @app.get("/v1/jobs/{job_id}/result")
    def get_result(
        job_id: str,
        include_pii: bool = False,
        x_pii_api_key: str | None = Header(default=None, alias="X-PII-API-Key"),
        tenant_id: str = Depends(authenticate),
    ) -> JSONResponse:
        try:
            record = store.get(job_id, tenant_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Job not found") from error
        if record.status != "succeeded" or not record.result_path:
            raise HTTPException(status_code=409, detail="Result is not ready")
        result_path = Path(record.result_path)
        resolved_result_path = result_path.resolve()
        if (
            not result_path.is_file()
            or resolved_result_path.parent != results_dir.resolve()
        ):
            raise HTTPException(status_code=500, detail="Result storage is inconsistent")
        try:
            result = result_vault.read_json(
                resolved_result_path,
                tenant_id=tenant_id,
                job_id=job_id,
            )
        except (OSError, ValueError) as error:
            raise HTTPException(
                status_code=500, detail="Result storage is inconsistent"
            ) from error
        if include_pii:
            expected_pii_key = (settings.tenant_pii_keys or {}).get(tenant_id)
            if not expected_pii_key or not x_pii_api_key or not hmac.compare_digest(
                x_pii_api_key, expected_pii_key
            ):
                raise HTTPException(status_code=403, detail="PII access is not authorized")
            return JSONResponse(result)
        return JSONResponse(public_redacted_result(result))

    return app
