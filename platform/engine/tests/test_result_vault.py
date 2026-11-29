from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

from azcall.result_vault import (
    MAGIC,
    ResultVault,
    TenantKeyring,
    parse_tenant_keyrings,
)


KEY_A = bytes(range(32))
KEY_B = bytes(range(31, -1, -1))


class ResultVaultTests(unittest.TestCase):
    def test_keyring_parser_requires_a_32_byte_active_key(self) -> None:
        encoded = base64.b64encode(KEY_A).decode("ascii")
        parsed = parse_tenant_keyrings(
            json.dumps({"tenant-a": {"active": "v1", "keys": {"v1": encoded}}}),
            required_tenants={"tenant-a"},
        )
        self.assertEqual(parsed["tenant-a"].active, "v1")
        self.assertEqual(parsed["tenant-a"].keys["v1"], KEY_A)
        with self.assertRaisesRegex(ValueError, "32 bytes"):
            parse_tenant_keyrings(
                json.dumps(
                    {
                        "tenant-a": {
                            "active": "v1",
                            "keys": {"v1": base64.b64encode(b"short").decode("ascii")},
                        }
                    }
                )
            )

    def test_encrypted_roundtrip_hides_plaintext(self) -> None:
        vault = ResultVault(
            {"tenant-a": TenantKeyring(active="v1", keys={"v1": KEY_A})}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.azr"
            vault.write_json(
                path,
                {"private": "0551234567", "value": 7},
                tenant_id="tenant-a",
                job_id="job-a",
            )
            raw = path.read_bytes()
            restored = vault.read_json(
                path, tenant_id="tenant-a", job_id="job-a"
            )
            leftovers = list(Path(directory).glob("*.tmp"))
        self.assertTrue(raw.startswith(MAGIC))
        self.assertNotIn(b"0551234567", raw)
        self.assertEqual(restored, {"private": "0551234567", "value": 7})
        self.assertEqual(leftovers, [])

    def test_tenant_and_job_are_authenticated_as_aad(self) -> None:
        vault = ResultVault(
            {
                "tenant-a": TenantKeyring(active="v1", keys={"v1": KEY_A}),
                "tenant-b": TenantKeyring(active="v1", keys={"v1": KEY_A}),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.azr"
            vault.write_json(path, {"ok": True}, tenant_id="tenant-a", job_id="job-a")
            with self.assertRaisesRegex(ValueError, "authentication failed"):
                vault.read_json(path, tenant_id="tenant-b", job_id="job-a")
            with self.assertRaisesRegex(ValueError, "authentication failed"):
                vault.read_json(path, tenant_id="tenant-a", job_id="job-b")

    def test_ciphertext_tampering_is_rejected(self) -> None:
        vault = ResultVault(
            {"tenant-a": TenantKeyring(active="v1", keys={"v1": KEY_A})}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.azr"
            vault.write_json(path, {"ok": True}, tenant_id="tenant-a", job_id="job-a")
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 1
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "authentication failed"):
                vault.read_json(path, tenant_id="tenant-a", job_id="job-a")

    def test_historical_key_remains_readable_after_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.azr"
            ResultVault(
                {"tenant-a": TenantKeyring(active="v1", keys={"v1": KEY_A})}
            ).write_json(path, {"version": 1}, tenant_id="tenant-a", job_id="job-a")
            rotated = ResultVault(
                {
                    "tenant-a": TenantKeyring(
                        active="v2", keys={"v1": KEY_A, "v2": KEY_B}
                    )
                }
            )
            restored = rotated.read_json(
                path, tenant_id="tenant-a", job_id="job-a"
            )
        self.assertEqual(restored["version"], 1)

    def test_plaintext_requires_explicit_legacy_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text('{"legacy":true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Plaintext"):
                ResultVault().read_json(path, tenant_id="tenant-a", job_id="job-a")
            restored = ResultVault(allow_legacy_plaintext_read=True).read_json(
                path, tenant_id="tenant-a", job_id="job-a"
            )
        self.assertTrue(restored["legacy"])


if __name__ == "__main__":
    unittest.main()
