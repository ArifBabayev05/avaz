from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from azcall.result_vault import MAGIC, TenantKeyring
from azcall.voiceprint_store import (
    VoiceprintStore,
    speaker_embedding_model_id,
    validate_operator_id,
)


KEY_A = bytes(range(32))
KEY_B = bytes(range(31, -1, -1))


class VoiceprintStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = VoiceprintStore(
            self.root,
            {
                "tenant-a": TenantKeyring(active="v1", keys={"v1": KEY_A}),
                "tenant-b": TenantKeyring(active="v1", keys={"v1": KEY_B}),
            },
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write(self, tenant: str = "tenant-a", operator: str = "operator-01"):
        return self.store.write(
            tenant_id=tenant,
            operator_id=operator,
            embedding=np.array([3.0, 4.0, 0.0]),
            model_id="titanet-v1",
            enrollment_speech_sec=8.4,
            consent_reference="consent-ticket-123",
        )

    def test_encrypted_roundtrip_exposes_only_safe_metadata(self) -> None:
        record = self._write()
        files = list(self.root.rglob("*.azv"))
        raw = files[0].read_bytes()
        restored = self.store.read("tenant-a", "operator-01")
        self.assertEqual(len(files), 1)
        self.assertTrue(raw.startswith(MAGIC))
        self.assertNotIn(b"operator-01", raw)
        self.assertNotIn(b"consent-ticket-123", raw)
        self.assertTrue(np.allclose(restored.embedding, [0.6, 0.8, 0.0]))
        self.assertFalse(record.public_metadata()["embedding_exposed"])
        self.assertNotIn("consent_reference", record.public_metadata())

    def test_same_operator_id_is_tenant_isolated(self) -> None:
        self._write("tenant-a")
        with self.assertRaises(KeyError):
            self.store.read("tenant-b", "operator-01")
        self._write("tenant-b")
        files = list(self.root.rglob("*.azv"))
        self.assertEqual(len(files), 2)
        self.assertNotEqual(files[0].name, files[1].name)

    def test_ciphertext_tampering_is_rejected(self) -> None:
        self._write()
        path = next(self.root.rglob("*.azv"))
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            self.store.read("tenant-a", "operator-01")

    def test_delete_is_scoped_and_idempotent(self) -> None:
        self._write()
        self.assertFalse(self.store.delete("tenant-b", "operator-01"))
        self.assertTrue(self.store.delete("tenant-a", "operator-01"))
        self.assertFalse(self.store.delete("tenant-a", "operator-01"))

    def test_invalid_operator_and_consent_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "operator_id"):
            validate_operator_id("../escape")
        with self.assertRaisesRegex(ValueError, "consent"):
            self.store.write(
                tenant_id="tenant-a",
                operator_id="operator-01",
                embedding=[1.0, 0.0],
                model_id="test",
                enrollment_speech_sec=8.0,
                consent_reference="",
            )

    def test_embedding_model_id_changes_with_model_content(self) -> None:
        model = self.root / "speaker.onnx"
        model.write_bytes(b"model-v1")
        first = speaker_embedding_model_id(model)
        speaker_embedding_model_id.cache_clear()
        model.write_bytes(b"model-v2")
        second = speaker_embedding_model_id(model)
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("speaker.onnx:sha256:"))


if __name__ == "__main__":
    unittest.main()
