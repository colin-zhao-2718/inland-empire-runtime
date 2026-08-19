from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from inland_empire.logic.fact_memory import MemoryPipelineOutcome
from inland_empire.memory_runtime.maintenance import MemoryMaintenanceWorker
from inland_empire.persistence import runtime_store as database
from tests.path_helpers import build_runtime_test_paths


@pytest.fixture(autouse=True)
def restore_database_path():
    from inland_empire.persistence.sqlite import connection

    original = connection.DB_PATH
    yield
    database.set_db_path(original)


@pytest.fixture
def job_db(tmp_path):
    database.set_db_path(str(build_runtime_test_paths(tmp_path).runtime_db))
    database.init_db()
    yield database


def _turn(job_db, username: str, content: str = "hello"):
    user_id = job_db.create_user(username, "hash")
    user_message_id = job_db.save_message(user_id, "user", content)
    assistant_message_id = job_db.save_message(user_id, "assistant", "ok")
    return user_id, user_message_id, assistant_message_id


def test_enqueue_is_durable_and_idempotent(job_db):
    user_id, user_message_id, assistant_message_id = _turn(job_db, "job-enqueue")
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)

    first = job_db.enqueue_memory_maintenance_job(
        user_id, user_message_id, assistant_message_id, source={}, now=now
    )
    second = job_db.enqueue_memory_maintenance_job(
        user_id, user_message_id, assistant_message_id, source={}, now=now
    )

    assert first["job_id"] == second["job_id"]
    assert job_db.memory_maintenance_health(now=now)["counts"] == {"pending": 1}


def test_turn_messages_and_job_commit_atomically(job_db):
    user_id = job_db.create_user("job-atomic", "hash")

    saved = job_db.save_turn_with_memory_job(
        user_id,
        "hello",
        "reply",
        assistant_monologues=[],
        env_context={"source": "test"},
    )

    history = job_db.get_chat_history(user_id, order="ASC")
    assert [row["id"] for row in history] == [
        saved["user_message_id"],
        saved["assistant_message_id"],
    ]
    claimed = job_db.claim_memory_maintenance_job("atomic-worker")
    assert claimed is not None
    assert claimed["user_message_id"] == saved["user_message_id"]


def test_turn_transaction_rolls_back_messages_when_job_insert_fails(job_db):
    user_id = job_db.create_user("job-rollback", "hash")
    conn = job_db.get_db()
    conn.execute(
        """
        CREATE TRIGGER reject_memory_job BEFORE INSERT ON memory_maintenance_jobs
        BEGIN SELECT RAISE(ABORT, 'test job failure'); END
        """
    )
    conn.commit()
    conn.close()

    with pytest.raises(Exception, match="test job failure"):
        job_db.save_turn_with_memory_job(
            user_id,
            "must rollback",
            "must rollback too",
            assistant_monologues=[],
            env_context={},
        )

    assert job_db.get_chat_history(user_id) == []


def test_claim_orders_jobs_per_persona_but_allows_other_persona(job_db):
    user_a = job_db.create_user("job-order-a", "hash")
    a1 = job_db.save_message(user_a, "user", "a1")
    job_db.save_message(user_a, "assistant", "ok")
    a2 = job_db.save_message(user_a, "user", "a2")
    a2_reply = job_db.save_message(user_a, "assistant", "ok")
    user_b, b1, b1_reply = _turn(job_db, "job-order-b")
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    job_db.enqueue_memory_maintenance_job(user_a, a1, a1 + 1, source={}, now=now)
    job_db.enqueue_memory_maintenance_job(user_a, a2, a2_reply, source={}, now=now)
    job_db.enqueue_memory_maintenance_job(user_b, b1, b1_reply, source={}, now=now)

    first = job_db.claim_memory_maintenance_job("worker-1", now=now)
    second = job_db.claim_memory_maintenance_job("worker-2", now=now)

    assert first is not None and first["user_message_id"] == a1
    assert second is not None and second["user_id"] == user_b
    assert job_db.claim_memory_maintenance_job("worker-3", now=now) is None


def test_expired_lease_is_recovered_after_restart(job_db):
    user_id, message_id, reply_id = _turn(job_db, "job-lease")
    now = datetime(2026, 8, 19, tzinfo=timezone.utc)
    job_db.enqueue_memory_maintenance_job(user_id, message_id, reply_id, source={}, now=now)
    claimed = job_db.claim_memory_maintenance_job(
        "dead-worker", now=now, lease_seconds=5
    )
    assert claimed is not None

    recovered = job_db.claim_memory_maintenance_job(
        "new-worker", now=now + timedelta(seconds=6), lease_seconds=5
    )

    assert recovered is not None and recovered["job_id"] == claimed["job_id"]
    assert recovered["attempt_count"] == 2


def test_worker_success_completes_job(job_db, monkeypatch):
    user_id, message_id, reply_id = _turn(job_db, "job-success")
    job_db.enqueue_memory_maintenance_job(user_id, message_id, reply_id, source={})
    calls = []

    def processor(persona_id: str, user_message_id: int) -> MemoryPipelineOutcome:
        calls.append((persona_id, user_message_id))
        return MemoryPipelineOutcome(ok=True, candidate_counts={"committed": 1})

    monkeypatch.setenv("MEMORY_MAINTENANCE_TIMEOUT_SECONDS", "1")
    result = MemoryMaintenanceWorker(worker_id="worker", processor=processor).run_once()

    assert result is not None and result["status"] == "succeeded"
    assert calls == [(user_id, message_id)]
    assert job_db.memory_maintenance_health()["counts"] == {"succeeded": 1}


def test_worker_timeout_retries_then_dead_letters(job_db, monkeypatch):
    user_id, message_id, reply_id = _turn(job_db, "job-timeout")
    now = datetime.now(timezone.utc)
    job_db.enqueue_memory_maintenance_job(
        user_id, message_id, reply_id, source={}, now=now, max_attempts=2
    )

    def slow_processor(_persona_id: str, _message_id: int) -> MemoryPipelineOutcome:
        time.sleep(0.1)
        return MemoryPipelineOutcome(ok=True)

    monkeypatch.setenv("MEMORY_MAINTENANCE_TIMEOUT_SECONDS", "0.01")
    monkeypatch.setenv("MEMORY_MAINTENANCE_RETRY_BASE_SECONDS", "0")
    worker = MemoryMaintenanceWorker(worker_id="timeout-worker", processor=slow_processor)

    first = worker.run_once()
    second = worker.run_once()

    assert first is not None and first["status"] == "retry_wait"
    assert second is not None and second["status"] == "dead"
    assert job_db.memory_maintenance_health()["status"] == "degraded"


def test_failure_backoff_does_not_block_other_persona(job_db, monkeypatch):
    user_a, a1, a1_reply = _turn(job_db, "job-fail-a")
    user_b, b1, b1_reply = _turn(job_db, "job-fail-b")
    job_db.enqueue_memory_maintenance_job(user_a, a1, a1_reply, source={})
    job_db.enqueue_memory_maintenance_job(user_b, b1, b1_reply, source={})

    def processor(persona_id: str, _message_id: int) -> MemoryPipelineOutcome:
        if persona_id == user_a:
            return MemoryPipelineOutcome(
                ok=False, error_code="TEST_FAILURE", error_type="ExpectedFailure"
            )
        return MemoryPipelineOutcome(ok=True)

    monkeypatch.setenv("MEMORY_MAINTENANCE_RETRY_BASE_SECONDS", "60")
    worker = MemoryMaintenanceWorker(worker_id="worker", processor=processor)
    first = worker.run_once()
    second = worker.run_once()

    assert first is not None and first["status"] == "retry_wait"
    assert second is not None and second["status"] == "succeeded"
