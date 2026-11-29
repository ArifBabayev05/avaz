from __future__ import annotations

import base64
import binascii
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


MAGIC = b"AZCALLR1"
NONCE_BYTES = 12
KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,32}$")


@dataclass(frozen=True, slots=True)
class TenantKeyring:
    active: str
    keys: dict[str, bytes] = field(repr=False)


def parse_tenant_keyrings(
    raw: str,
    *,
    required_tenants: set[str] | None = None,
) -> dict[str, TenantKeyring]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Tenant data key JSON is invalid") from error
    if not isinstance(value, dict):
        raise ValueError("Tenant data keys must be a JSON object")
    result: dict[str, TenantKeyring] = {}
    for tenant_id, configuration in value.items():
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("Tenant data key has an invalid tenant id")
        if not isinstance(configuration, dict):
            raise ValueError(f"Tenant {tenant_id} keyring must be an object")
        active = configuration.get("active")
        encoded_keys = configuration.get("keys")
        if not isinstance(active, str) or not KEY_ID_PATTERN.fullmatch(active):
            raise ValueError(f"Tenant {tenant_id} has an invalid active key id")
        if not isinstance(encoded_keys, dict) or not encoded_keys:
            raise ValueError(f"Tenant {tenant_id} keyring has no keys")
        keys: dict[str, bytes] = {}
        for key_id, encoded in encoded_keys.items():
            if not isinstance(key_id, str) or not KEY_ID_PATTERN.fullmatch(key_id):
                raise ValueError(f"Tenant {tenant_id} has an invalid key id")
            if not isinstance(encoded, str):
                raise ValueError(f"Tenant {tenant_id} key {key_id} is not base64")
            try:
                key = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise ValueError(
                    f"Tenant {tenant_id} key {key_id} is not valid base64"
                ) from error
            if len(key) != 32:
                raise ValueError(
                    f"Tenant {tenant_id} key {key_id} must decode to 32 bytes"
                )
            keys[key_id] = key
        if active not in keys:
            raise ValueError(f"Tenant {tenant_id} active key is missing")
        result[tenant_id] = TenantKeyring(active=active, keys=keys)

    missing = (required_tenants or set()) - set(result)
    if missing:
        raise ValueError("Tenant data keys are missing for configured tenants")
    return result


class ResultVault:
    def __init__(
        self,
        keyrings: dict[str, TenantKeyring] | None = None,
        *,
        allow_plaintext_write: bool = False,
        allow_legacy_plaintext_read: bool = False,
    ) -> None:
        self.keyrings = keyrings or {}
        self.allow_plaintext_write = allow_plaintext_write
        self.allow_legacy_plaintext_read = allow_legacy_plaintext_read

    def encrypted_for(self, tenant_id: str) -> bool:
        return tenant_id in self.keyrings

    @staticmethod
    def _aad(tenant_id: str, job_id: str, key_id: str) -> bytes:
        return f"azcall-result-v1\0{tenant_id}\0{job_id}\0{key_id}".encode("utf-8")

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def write_json(
        self,
        path: str | Path,
        value: dict,
        *,
        tenant_id: str,
        job_id: str,
    ) -> None:
        target = Path(path)
        plaintext = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        keyring = self.keyrings.get(tenant_id)
        if keyring is None:
            if not self.allow_plaintext_write:
                raise RuntimeError("No result encryption key is configured for tenant")
            self._atomic_write(target, plaintext)
            return
        key_id = keyring.active
        key_id_bytes = key_id.encode("ascii")
        nonce = os.urandom(NONCE_BYTES)
        ciphertext = AESGCM(keyring.keys[key_id]).encrypt(
            nonce,
            plaintext,
            self._aad(tenant_id, job_id, key_id),
        )
        envelope = MAGIC + bytes([len(key_id_bytes)]) + key_id_bytes + nonce + ciphertext
        self._atomic_write(target, envelope)

    def read_json(
        self,
        path: str | Path,
        *,
        tenant_id: str,
        job_id: str,
    ) -> dict:
        payload = Path(path).read_bytes()
        if not payload.startswith(MAGIC):
            if not self.allow_legacy_plaintext_read:
                raise ValueError("Plaintext result storage is not allowed")
            try:
                value = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("Legacy result JSON is invalid") from error
            if not isinstance(value, dict):
                raise ValueError("Result JSON must be an object")
            return value

        cursor = len(MAGIC)
        if len(payload) <= cursor:
            raise ValueError("Encrypted result envelope is truncated")
        key_id_length = payload[cursor]
        cursor += 1
        minimum_size = cursor + key_id_length + NONCE_BYTES + 16
        if key_id_length == 0 or len(payload) < minimum_size:
            raise ValueError("Encrypted result envelope is truncated")
        try:
            key_id = payload[cursor : cursor + key_id_length].decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError("Encrypted result key id is invalid") from error
        cursor += key_id_length
        nonce = payload[cursor : cursor + NONCE_BYTES]
        ciphertext = payload[cursor + NONCE_BYTES :]
        keyring = self.keyrings.get(tenant_id)
        key = keyring.keys.get(key_id) if keyring else None
        if key is None:
            raise ValueError("No matching result decryption key is configured")
        try:
            plaintext = AESGCM(key).decrypt(
                nonce,
                ciphertext,
                self._aad(tenant_id, job_id, key_id),
            )
        except InvalidTag as error:
            raise ValueError("Encrypted result authentication failed") from error
        try:
            value = json.loads(plaintext.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Decrypted result JSON is invalid") from error
        if not isinstance(value, dict):
            raise ValueError("Result JSON must be an object")
        return value
