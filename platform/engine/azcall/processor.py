from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from .jobstore import JobRecord, JobStore
from .pipeline import AzCallPipeline
from .result_vault import ResultVault
from .voiceprint_store import VoiceprintStore


LOGGER = logging.getLogger(__name__)


class ProcessingContractError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class JobProcessor:
    def __init__(
        self,
        store: JobStore,
        results_dir: str | Path,
        pipeline_factory: Callable[[], AzCallPipeline],
        result_vault: ResultVault,
        *,
        retain_audio: bool = False,
        voiceprint_store: VoiceprintStore | None = None,
        result_enhancer: Callable[[Path, dict], dict] | None = None,
    ) -> None:
        self.store = store
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_factory = pipeline_factory
        self.result_vault = result_vault
        self.retain_audio = retain_audio
        self.voiceprint_store = voiceprint_store
        self.result_enhancer = result_enhancer
        self._pipeline: AzCallPipeline | None = None
        self._pipeline_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _get_pipeline(self) -> AzCallPipeline:
        with self._pipeline_lock:
            if self._pipeline is None:
                self._pipeline = self.pipeline_factory()
            return self._pipeline

    def process(self, record: JobRecord, operator_name: str | None = None) -> None:
        input_path = Path(record.input_path)
        if record.status == "queued":
            record = self.store.update(record.id, record.tenant_id, "processing")
        try:
            with self._inference_lock:
                pipeline = self._get_pipeline()
                operator_voiceprint = None
                if record.operator_id:
                    if self.voiceprint_store is None:
                        raise ProcessingContractError(
                            "OPERATOR_VOICEPRINT_STORE_UNAVAILABLE"
                        )
                    try:
                        voiceprint = self.voiceprint_store.read(
                            record.tenant_id, record.operator_id
                        )
                    except KeyError as error:
                        raise ProcessingContractError(
                            "OPERATOR_VOICEPRINT_NOT_FOUND"
                        ) from error
                    expected_model_id = getattr(
                        pipeline, "voiceprint_model_id", None
                    )
                    if (
                        expected_model_id is not None
                        and voiceprint.model_id != expected_model_id
                    ):
                        raise ProcessingContractError(
                            "OPERATOR_VOICEPRINT_MODEL_MISMATCH"
                        )
                    operator_voiceprint = voiceprint.embedding
                result = pipeline.process(
                    input_path,
                    operator_name=operator_name or record.operator_name,
                    operator_voiceprint=operator_voiceprint,
                    operator_channel=record.operator_channel,
                )
                result_dict = result.to_dict()
                if self.result_enhancer is not None:
                    result_dict = self.result_enhancer(input_path, result_dict)
            result_dict["audio"]["path"] = f"job://{record.id}"
            suffix = (
                ".azr"
                if self.result_vault.encrypted_for(record.tenant_id)
                else ".json"
            )
            result_path = self.results_dir / f"{record.id}{suffix}"
            self.result_vault.write_json(
                result_path,
                result_dict,
                tenant_id=record.tenant_id,
                job_id=record.id,
            )
            self.store.update(
                record.id,
                record.tenant_id,
                "succeeded",
                result_path=str(result_path),
            )
        except ProcessingContractError as error:
            LOGGER.warning(
                "Job processing contract failure job_id=%s error_code=%s",
                record.id,
                error.code,
            )
            self.store.update(
                record.id,
                record.tenant_id,
                "failed",
                error_code=error.code,
            )
        except ValueError:
            LOGGER.exception(
                "Job input contract failure job_id=%s", record.id
            )
            self.store.update(
                record.id,
                record.tenant_id,
                "failed",
                error_code="PROCESSING_INPUT_CONTRACT_ERROR",
            )
        except Exception as error:
            LOGGER.exception(
                "Job processing failure job_id=%s error_type=%s",
                record.id,
                type(error).__name__,
            )
            self.store.update(
                record.id,
                record.tenant_id,
                "failed",
                error_code=f"PROCESSING_{type(error).__name__.upper()}",
            )
        finally:
            if not self.retain_audio:
                input_path.unlink(missing_ok=True)
