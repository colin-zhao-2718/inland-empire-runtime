"""Leased worker for durable post-persist memory maintenance jobs."""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from inland_empire import config
from inland_empire.logic.fact_memory import (
    MemoryPipelineOutcome,
    run_post_persist_memory_pipeline,
)
from inland_empire.persistence import runtime_store as database

Processor = Callable[[str, int], MemoryPipelineOutcome]


class MemoryMaintenanceTimeoutError(TimeoutError):
    pass


def default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _run_with_timeout(
    operation: Callable[[], MemoryPipelineOutcome], timeout_seconds: float
) -> MemoryPipelineOutcome:
    if (
        timeout_seconds <= 0
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
    ):
        return operation()

    def _raise_timeout(_signum, _frame) -> None:
        raise MemoryMaintenanceTimeoutError(
            f"Memory maintenance exceeded {timeout_seconds:.3f}s"
        )

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return operation()
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


class MemoryMaintenanceWorker:
    def __init__(
        self,
        *,
        worker_id: str | None = None,
        processor: Processor = run_post_persist_memory_pipeline,
    ) -> None:
        self.worker_id = worker_id or default_worker_id()
        self.processor = processor

    def run_once(self) -> dict[str, Any] | None:
        timeout_seconds = config.memory_maintenance_timeout_seconds()
        job = database.claim_memory_maintenance_job(
            self.worker_id,
            lease_seconds=max(
                config.memory_maintenance_lease_seconds(), timeout_seconds + 5.0
            ),
        )
        if job is None:
            return None
        started = time.monotonic()
        try:
            outcome = _run_with_timeout(
                lambda: self.processor(job["user_id"], int(job["user_message_id"])),
                timeout_seconds,
            )
            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            payload = {**asdict(outcome), "worker_duration_ms": elapsed_ms}
            if outcome.ok:
                database.complete_memory_maintenance_job(
                    job["job_id"], self.worker_id, result=payload
                )
                return {"job_id": job["job_id"], "status": "succeeded", **payload}
            failure = database.fail_memory_maintenance_job(
                job["job_id"],
                self.worker_id,
                error_code=outcome.error_code or "MEMORY_PIPELINE_FAILED",
                error_type=outcome.error_type or "MemoryPipelineFailure",
                retry_base_seconds=config.memory_maintenance_retry_base_seconds(),
            )
            return {**failure, **payload}
        except MemoryMaintenanceTimeoutError:
            return database.fail_memory_maintenance_job(
                job["job_id"],
                self.worker_id,
                error_code="MEMORY_MAINTENANCE_TIMEOUT",
                error_type="MemoryMaintenanceTimeoutError",
                retry_base_seconds=config.memory_maintenance_retry_base_seconds(),
            )
        except Exception as exc:
            return database.fail_memory_maintenance_job(
                job["job_id"],
                self.worker_id,
                error_code="MEMORY_MAINTENANCE_WORKER_FAILED",
                error_type=type(exc).__name__,
                retry_base_seconds=config.memory_maintenance_retry_base_seconds(),
            )

    def run_until_idle(self, *, max_jobs: int | None = None) -> dict[str, Any]:
        processed: list[dict[str, Any]] = []
        while max_jobs is None or len(processed) < max_jobs:
            result = self.run_once()
            if result is None:
                break
            processed.append(result)
        return {
            "worker_id": self.worker_id,
            "processed": processed,
            "health": database.memory_maintenance_health(),
        }
