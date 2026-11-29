from __future__ import annotations

import os
import socket
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .azure_role_resolver import make_enhancer as make_azure_role_enhancer
from .jobstore import JobStore
from .llm_fusion import FusionEnhancer
from .pipeline import AzCallPipeline, PipelineConfig
from .processor import JobProcessor
from .production_ensemble import (
    ProductionEnsembleEnhancer,
    production_ensemble_config_from_env,
)
from .result_vault import ResultVault, parse_tenant_keyrings
from .voiceprint_store import VoiceprintStore


def _heartbeat_lease(
    store: JobStore,
    *,
    job_id: str,
    tenant_id: str,
    worker_id: str,
    lease_seconds: float,
    heartbeat_seconds: float,
    stop: threading.Event,
) -> None:
    while not stop.wait(heartbeat_seconds):
        try:
            renewed = store.renew_lease(
                job_id,
                tenant_id,
                worker_id,
                lease_seconds=lease_seconds,
            )
        except sqlite3.Error:
            continue
        if not renewed:
            return


def pipeline_config_from_env() -> PipelineConfig:
    segmentation = os.environ.get("AZCALL_SEGMENTATION_MODEL")
    embedding = os.environ.get("AZCALL_EMBEDDING_MODEL")
    if not segmentation or not embedding:
        raise RuntimeError("AZCALL_SEGMENTATION_MODEL and AZCALL_EMBEDDING_MODEL are required")
    return PipelineConfig(
        segmentation_model=segmentation,
        embedding_model=embedding,
        whisper_model=os.environ.get("AZCALL_WHISPER_MODEL", "turbo"),
        fallback_whisper_model=os.environ.get("AZCALL_FALLBACK_WHISPER_MODEL"),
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
            float(os.environ.get("AZCALL_OVERLAP_PROBABILITY_THRESHOLD", "0.2"))
            if os.environ.get("AZCALL_OVERLAP_DETECTOR_ENABLED", "false").lower()
            == "true"
            else None
        ),
    )


def main() -> None:
    storage_dir = Path(os.environ.get("AZCALL_STORAGE_DIR", "./azcall-data"))
    raw_data_keys = os.environ.get("AZCALL_TENANT_DATA_KEYS_JSON")
    if not raw_data_keys:
        raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is required")
    try:
        keyrings = parse_tenant_keyrings(raw_data_keys)
        result_vault = ResultVault(keyrings)
    except ValueError as error:
        raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is invalid") from error
    store = JobStore(storage_dir / "jobs.sqlite3")
    ensemble_config = production_ensemble_config_from_env()
    # Optional: resolve operator/customer for local results with Azure LLM judges, e.g.
    # AZCALL_AZURE_ROLE_JUDGES=azure/gpt-5.4-mini,azure/gpt-5-mini,azure/DeepSeek-V4-Flash
    azure_judges = [
        model.strip()
        for model in os.environ.get("AZCALL_AZURE_ROLE_JUDGES", "").split(",")
        if model.strip()
    ]
    # Optional: fuse several ASR hypotheses with an Azure LLM before roles are judged, e.g.
    # AZCALL_FUSION_LLM=gpt-5.6-sol AZCALL_FUSION_MODELS=/models/v1,/models/v2,/models/base
    local_enhancers = []
    if os.environ.get("AZCALL_FUSION_LLM", "").strip():
        local_enhancers.append(FusionEnhancer())
    if azure_judges:
        local_enhancers.append(make_azure_role_enhancer(azure_judges))

    def chained(audio_path, result):
        for enhance in local_enhancers:
            result = enhance(audio_path, result)
        return result

    result_enhancer = (
        ProductionEnsembleEnhancer(ensemble_config)
        if ensemble_config is not None
        else (chained if local_enhancers else None)
    )
    processor = JobProcessor(
        store,
        storage_dir / "results",
        lambda: AzCallPipeline(pipeline_config_from_env()),
        result_vault,
        retain_audio=os.environ.get("AZCALL_RETAIN_AUDIO", "false").lower()
        == "true",
        voiceprint_store=VoiceprintStore(storage_dir / "voiceprints", keyrings),
        result_enhancer=result_enhancer,
    )
    worker_id = os.environ.get("AZCALL_WORKER_ID", "").strip() or (
        f"{socket.gethostname()}-{uuid.uuid4().hex}"
    )
    lease_seconds = float(os.environ.get("AZCALL_WORKER_LEASE_SEC", "600"))
    heartbeat_seconds = float(
        os.environ.get(
            "AZCALL_WORKER_HEARTBEAT_SEC",
            str(min(30.0, lease_seconds / 3.0)),
        )
    )
    if lease_seconds <= 0:
        raise RuntimeError("AZCALL_WORKER_LEASE_SEC must be positive")
    if heartbeat_seconds <= 0 or heartbeat_seconds >= lease_seconds:
        raise RuntimeError(
            "AZCALL_WORKER_HEARTBEAT_SEC must be positive and shorter than the lease"
        )
    recover_expired = (
        os.environ.get("AZCALL_REQUEUE_PROCESSING_ON_START", "true").lower()
        == "true"
    )
    poll_seconds = float(os.environ.get("AZCALL_WORKER_POLL_SEC", "1.0"))
    while True:
        record = store.claim_next(
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            recover_expired=recover_expired,
        )
        if record is None:
            time.sleep(poll_seconds)
            continue
        stop_heartbeat = threading.Event()
        heartbeat = threading.Thread(
            target=_heartbeat_lease,
            kwargs={
                "store": store,
                "job_id": record.id,
                "tenant_id": record.tenant_id,
                "worker_id": worker_id,
                "lease_seconds": lease_seconds,
                "heartbeat_seconds": heartbeat_seconds,
                "stop": stop_heartbeat,
            },
            name=f"azcall-lease-{record.id[:8]}",
            daemon=True,
        )
        heartbeat.start()
        try:
            processor.process(record)
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=heartbeat_seconds + 1.0)


if __name__ == "__main__":
    main()
