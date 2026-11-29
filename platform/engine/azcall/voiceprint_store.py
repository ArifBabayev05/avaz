from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .result_vault import ResultVault, TenantKeyring


OPERATOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,63}$")
VOICEPRINT_SCHEMA_VERSION = 1


@lru_cache(maxsize=8)
def speaker_embedding_model_id(model_path: str | Path) -> str:
    """Return a content-bound id so incompatible embeddings are never compared."""
    path = Path(model_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{path.name}:sha256:{digest.hexdigest()[:16]}"


def validate_operator_id(value: object) -> str:
    operator_id = str(value or "").strip()
    if not OPERATOR_ID_PATTERN.fullmatch(operator_id):
        raise ValueError(
            "operator_id must be 2-64 characters using letters, digits, dot, dash or underscore"
        )
    return operator_id


def _normalized_embedding(value) -> np.ndarray:
    embedding = np.asarray(value, dtype=np.float32).reshape(-1)
    if not 2 <= embedding.size <= 4096 or not np.all(np.isfinite(embedding)):
        raise ValueError("Voiceprint embedding is invalid")
    norm = float(np.linalg.norm(embedding))
    if norm <= 1e-8:
        raise ValueError("Voiceprint embedding norm is zero")
    return embedding / norm


@dataclass(slots=True)
class OperatorVoiceprint:
    operator_id: str
    model_id: str
    enrollment_speech_sec: float
    consent_reference: str = field(repr=False)
    created_at: str = ""
    updated_at: str = ""
    embedding: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    def public_metadata(self) -> dict:
        return {
            "operator_id": self.operator_id,
            "model_id": self.model_id,
            "enrollment_speech_sec": self.enrollment_speech_sec,
            "consent_recorded": bool(self.consent_reference),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "embedding_present": True,
            "embedding_exposed": False,
        }


class VoiceprintStore:
    """Tenant-bound encrypted biometric store with opaque filesystem names."""

    def __init__(
        self,
        root: str | Path,
        keyrings: dict[str, TenantKeyring],
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.vault = ResultVault(keyrings)

    @staticmethod
    def _record_id(tenant_id: str, operator_id: str) -> str:
        return hashlib.sha256(
            f"azcall-voiceprint-v1\0{tenant_id}\0{operator_id}".encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _aad_id(operator_id: str) -> str:
        return f"operator-voiceprint:{operator_id}"

    def _path(self, tenant_id: str, operator_id: str) -> Path:
        digest = self._record_id(tenant_id, operator_id)
        return self.root / digest[:2] / f"{digest}.azv"

    def exists(self, tenant_id: str, operator_id: str) -> bool:
        operator_id = validate_operator_id(operator_id)
        return self._path(tenant_id, operator_id).is_file()

    def write(
        self,
        *,
        tenant_id: str,
        operator_id: str,
        embedding,
        model_id: str,
        enrollment_speech_sec: float,
        consent_reference: str,
    ) -> OperatorVoiceprint:
        operator_id = validate_operator_id(operator_id)
        consent_reference = str(consent_reference or "").strip()
        if not 3 <= len(consent_reference) <= 160 or any(
            ord(character) < 32 for character in consent_reference
        ):
            raise ValueError("A 3-160 character consent_reference is required")
        model_id = str(model_id or "").strip()
        if not model_id or len(model_id) > 120:
            raise ValueError("Voiceprint model_id is invalid")
        speech_sec = float(enrollment_speech_sec)
        if not 0.0 < speech_sec <= 300.0:
            raise ValueError("Enrollment speech duration is invalid")
        normalized = _normalized_embedding(embedding)
        now = datetime.now(UTC).isoformat()
        created_at = now
        if self.exists(tenant_id, operator_id):
            created_at = self.read(tenant_id, operator_id).created_at
        value = {
            "schema_version": VOICEPRINT_SCHEMA_VERSION,
            "operator_id": operator_id,
            "model_id": model_id,
            "enrollment_speech_sec": round(speech_sec, 3),
            "consent_reference": consent_reference,
            "created_at": created_at,
            "updated_at": now,
            "embedding_dim": int(normalized.size),
            "embedding": [float(item) for item in normalized],
        }
        self.vault.write_json(
            self._path(tenant_id, operator_id),
            value,
            tenant_id=tenant_id,
            job_id=self._aad_id(operator_id),
        )
        return self.read(tenant_id, operator_id)

    def read(self, tenant_id: str, operator_id: str) -> OperatorVoiceprint:
        operator_id = validate_operator_id(operator_id)
        path = self._path(tenant_id, operator_id)
        if not path.is_file():
            raise KeyError(operator_id)
        value = self.vault.read_json(
            path,
            tenant_id=tenant_id,
            job_id=self._aad_id(operator_id),
        )
        if (
            value.get("schema_version") != VOICEPRINT_SCHEMA_VERSION
            or value.get("operator_id") != operator_id
        ):
            raise ValueError("Encrypted voiceprint metadata is inconsistent")
        embedding = _normalized_embedding(value.get("embedding"))
        if int(value.get("embedding_dim", -1)) != embedding.size:
            raise ValueError("Encrypted voiceprint dimension is inconsistent")
        return OperatorVoiceprint(
            operator_id=operator_id,
            model_id=str(value.get("model_id", "")),
            enrollment_speech_sec=float(value.get("enrollment_speech_sec", 0.0)),
            consent_reference=str(value.get("consent_reference", "")),
            created_at=str(value.get("created_at", "")),
            updated_at=str(value.get("updated_at", "")),
            embedding=embedding,
        )

    def delete(self, tenant_id: str, operator_id: str) -> bool:
        operator_id = validate_operator_id(operator_id)
        path = self._path(tenant_id, operator_id)
        if not path.is_file():
            return False
        path.unlink()
        return True
