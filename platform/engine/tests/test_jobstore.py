from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

from azcall.jobstore import JobStore


class JobStoreTests(unittest.TestCase):
    def test_intake_job_is_not_claimable_until_audio_is_atomically_queued(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.sqlite3")
            created = store.create(
                "tenant",
                "pending",
                initial_status="intake",
            )
            before_upload = store.claim_next()
            queued = store.queue_input(
                created.id,
                "tenant",
                "validated.audio",
            )
            claimed = store.claim_next()

        self.assertIsNone(before_upload)
        self.assertEqual(queued.status, "queued")
        self.assertEqual(queued.input_path, "validated.audio")
        self.assertEqual(claimed.id, created.id)
        self.assertEqual(claimed.input_path, "validated.audio")

    def test_role_identity_metadata_survives_queue_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.sqlite3")
            created = store.create(
                "tenant",
                "audio.wav",
                operator_name="Agent",
                operator_id="agent-01",
            )
            claimed = store.claim_next()
        self.assertEqual(created.operator_id, "agent-01")
        self.assertEqual(claimed.operator_id, "agent-01")
        self.assertIsNone(claimed.operator_channel)
        self.assertEqual(claimed.worker_id, "legacy-worker")
        self.assertIsNotNone(claimed.lease_expires_at)

    def test_second_worker_cannot_requeue_or_claim_an_active_lease(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "jobs.sqlite3"
            first = JobStore(database)
            created = first.create("tenant", "audio.wav")
            claimed = first.claim_next(worker_id="worker-a", lease_seconds=60)

            second = JobStore(database)
            other = second.claim_next(worker_id="worker-b", lease_seconds=60)
            stored = second.get(created.id, "tenant")

        self.assertEqual(claimed.worker_id, "worker-a")
        self.assertIsNone(other)
        self.assertEqual(stored.status, "processing")
        self.assertEqual(stored.worker_id, "worker-a")

    def test_expired_lease_is_recovered_by_another_worker(self) -> None:
        started = datetime(2026, 8, 29, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.sqlite3")
            created = store.create("tenant", "audio.wav")
            with mock.patch("azcall.jobstore._utc_now", return_value=started):
                first = store.claim_next(worker_id="worker-a", lease_seconds=60)
            with mock.patch(
                "azcall.jobstore._utc_now",
                return_value=started + timedelta(seconds=61),
            ):
                recovered = store.claim_next(worker_id="worker-b", lease_seconds=60)

        self.assertEqual(first.id, created.id)
        self.assertEqual(recovered.id, created.id)
        self.assertEqual(recovered.worker_id, "worker-b")
        self.assertEqual(recovered.error_code, "RECOVERED_EXPIRED_WORKER_LEASE")

    def test_heartbeat_extends_the_active_worker_lease(self) -> None:
        started = datetime(2026, 8, 29, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.sqlite3")
            created = store.create("tenant", "audio.wav")
            with mock.patch("azcall.jobstore._utc_now", return_value=started):
                store.claim_next(worker_id="worker-a", lease_seconds=60)
            with mock.patch(
                "azcall.jobstore._utc_now",
                return_value=started + timedelta(seconds=30),
            ):
                renewed = store.renew_lease(
                    created.id,
                    "tenant",
                    "worker-a",
                    lease_seconds=60,
                )
            with mock.patch(
                "azcall.jobstore._utc_now",
                return_value=started + timedelta(seconds=61),
            ):
                other = store.claim_next(worker_id="worker-b", lease_seconds=60)

        self.assertTrue(renewed)
        self.assertIsNone(other)

    def test_queue_claim_query_uses_partial_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.sqlite3")
            store.create("tenant", "audio.wav")
            with store._connect() as connection:
                plan = connection.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT * FROM jobs
                    WHERE status = 'queued'
                    ORDER BY created_at
                    LIMIT 1
                    """
                ).fetchall()
            details = " ".join(str(row["detail"]) for row in plan)
        self.assertIn("idx_jobs_queued_created_at", details)


if __name__ == "__main__":
    unittest.main()
