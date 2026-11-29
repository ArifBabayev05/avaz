from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path


DEFAULT_LEASE_SECONDS = 600.0


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class JobRecord:
    id: str
    tenant_id: str
    status: str
    input_path: str
    operator_name: str | None
    operator_id: str | None
    operator_channel: int | None
    idempotency_key: str | None
    result_path: str | None
    error_code: str | None
    created_at: str
    updated_at: str
    worker_id: str | None = None
    lease_expires_at: str | None = None


class JobStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    operator_name TEXT,
                    operator_id TEXT,
                    operator_channel INTEGER,
                    idempotency_key TEXT,
                    result_path TEXT,
                    error_code TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "operator_name" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN operator_name TEXT")
            if "operator_id" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN operator_id TEXT")
            if "operator_channel" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN operator_channel INTEGER")
            if "idempotency_key" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN idempotency_key TEXT")
            if "worker_id" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN worker_id TEXT")
            if "lease_expires_at" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN lease_expires_at TEXT")
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_queued_created_at
                ON jobs(status, created_at)
                WHERE status = 'queued'
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_tenant_idempotency
                ON jobs(tenant_id, idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_processing_lease
                ON jobs(lease_expires_at)
                WHERE status = 'processing'
                """
            )
            connection.execute("PRAGMA optimize")

    def create(
        self,
        tenant_id: str,
        input_path: str,
        operator_name: str | None = None,
        idempotency_key: str | None = None,
        *,
        operator_id: str | None = None,
        operator_channel: int | None = None,
        initial_status: str = "queued",
    ) -> JobRecord:
        if operator_channel not in {None, 0, 1}:
            raise ValueError("operator_channel must be 0 or 1")
        if initial_status not in {"intake", "queued"}:
            raise ValueError("initial_status must be intake or queued")
        job_id = uuid.uuid4().hex
        now = _utc_now().isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs
                (id, tenant_id, status, input_path, operator_name, operator_id, operator_channel, idempotency_key, result_path, error_code, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    job_id,
                    tenant_id,
                    initial_status,
                    input_path,
                    operator_name,
                    operator_id,
                    operator_channel,
                    idempotency_key,
                    now,
                    now,
                ),
            )
        return self.get(job_id, tenant_id)

    def get_by_idempotency(
        self, tenant_id: str, idempotency_key: str
    ) -> JobRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE tenant_id = ? AND idempotency_key = ?",
                (tenant_id, idempotency_key),
            ).fetchone()
        return JobRecord(**dict(row)) if row is not None else None

    def get(self, job_id: str, tenant_id: str) -> JobRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ? AND tenant_id = ?",
                (job_id, tenant_id),
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return JobRecord(**dict(row))

    def update(
        self,
        job_id: str,
        tenant_id: str,
        status: str,
        *,
        result_path: str | None = None,
        error_code: str | None = None,
    ) -> JobRecord:
        if status not in {"queued", "processing", "succeeded", "failed"}:
            raise ValueError(f"Invalid job status: {status}")
        now = _utc_now().isoformat()
        clear_lease = status in {"queued", "succeeded", "failed"}
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = ?, result_path = COALESCE(?, result_path),
                    error_code = ?, updated_at = ?,
                    worker_id = CASE WHEN ? THEN NULL ELSE worker_id END,
                    lease_expires_at = CASE WHEN ? THEN NULL ELSE lease_expires_at END
                WHERE id = ? AND tenant_id = ?
                """,
                (
                    status,
                    result_path,
                    error_code,
                    now,
                    clear_lease,
                    clear_lease,
                    job_id,
                    tenant_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(job_id)
        return self.get(job_id, tenant_id)

    def set_input_path(
        self, job_id: str, tenant_id: str, input_path: str
    ) -> JobRecord:
        now = _utc_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET input_path = ?, updated_at = ? WHERE id = ? AND tenant_id = ?",
                (input_path, now, job_id, tenant_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(job_id)
        return self.get(job_id, tenant_id)

    def queue_input(
        self, job_id: str, tenant_id: str, input_path: str
    ) -> JobRecord:
        """Atomically publish a validated upload to workers."""
        now = _utc_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET input_path = ?, status = 'queued', updated_at = ?
                WHERE id = ? AND tenant_id = ? AND status = 'intake'
                """,
                (input_path, now, job_id, tenant_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(job_id)
        return self.get(job_id, tenant_id)

    def claim_next(
        self,
        *,
        worker_id: str = "legacy-worker",
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        recover_expired: bool = True,
    ) -> JobRecord | None:
        if not worker_id.strip():
            raise ValueError("worker_id cannot be empty")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        now_value = _utc_now()
        now = now_value.isoformat()
        lease_expires_at = (now_value + timedelta(seconds=lease_seconds)).isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            recovered = False
            if row is None and recover_expired:
                row = connection.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status = 'processing'
                      AND lease_expires_at IS NOT NULL
                      AND lease_expires_at <= ?
                    ORDER BY lease_expires_at, created_at
                    LIMIT 1
                    """,
                    (now,),
                ).fetchone()
                recovered = row is not None
            if row is None:
                return None
            connection.execute(
                """
                UPDATE jobs
                SET status = 'processing', updated_at = ?, worker_id = ?,
                    lease_expires_at = ?, error_code = ?
                WHERE id = ?
                """,
                (
                    now,
                    worker_id,
                    lease_expires_at,
                    "RECOVERED_EXPIRED_WORKER_LEASE" if recovered else None,
                    row["id"],
                ),
            )
            data = dict(row)
            data["status"] = "processing"
            data["updated_at"] = now
            data["worker_id"] = worker_id
            data["lease_expires_at"] = lease_expires_at
            data["error_code"] = (
                "RECOVERED_EXPIRED_WORKER_LEASE" if recovered else None
            )
            return JobRecord(**data)

    def renew_lease(
        self,
        job_id: str,
        tenant_id: str,
        worker_id: str,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
    ) -> bool:
        if not worker_id.strip():
            raise ValueError("worker_id cannot be empty")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        now_value = _utc_now()
        lease_expires_at = (now_value + timedelta(seconds=lease_seconds)).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET updated_at = ?, lease_expires_at = ?
                WHERE id = ? AND tenant_id = ? AND status = 'processing'
                  AND worker_id = ?
                """,
                (
                    now_value.isoformat(),
                    lease_expires_at,
                    job_id,
                    tenant_id,
                    worker_id,
                ),
            )
            return cursor.rowcount == 1

    def requeue_interrupted(self) -> int:
        """Explicitly recover every processing job.

        This remains available for controlled maintenance. Workers use leases
        instead so starting a second worker cannot steal an active job.
        """
        now = _utc_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'queued', error_code = 'RECOVERED_WORKER_RESTART',
                    updated_at = ?, worker_id = NULL, lease_expires_at = NULL
                WHERE status = 'processing'
                """,
                (now,),
            )
            return cursor.rowcount
