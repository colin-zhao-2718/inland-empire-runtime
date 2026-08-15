"""Tests for the stable error taxonomy and orthogonal-outcome reporting."""

import logging

from inland_empire.errors import (
    MEMORY_PIPELINE_FAILED,
    REFERENCE_CORPUS_DELETE_FAILED,
    RUNTIME_DATA_UNREADABLE,
    VECTOR_OPERATION_FAILED,
    InlandEmpireError,
)


class TestInlandEmpireError:
    def test_carries_stable_code_and_message(self):
        err = InlandEmpireError("SOME_CODE", "human message")
        assert err.code == "SOME_CODE"
        assert err.message == "human message"
        assert "[SOME_CODE]" in str(err)

    def test_renders_cause_chain(self):
        cause = ValueError("boom")
        err = InlandEmpireError("SOME_CODE", "wrapped", cause=cause)
        assert "ValueError: boom" in str(err)

    def test_codes_are_stable_constants(self):
        assert MEMORY_PIPELINE_FAILED == "MEMORY_PIPELINE_FAILED"
        assert RUNTIME_DATA_UNREADABLE == "RUNTIME_DATA_UNREADABLE"
        assert VECTOR_OPERATION_FAILED == "VECTOR_OPERATION_FAILED"
        assert REFERENCE_CORPUS_DELETE_FAILED == "REFERENCE_CORPUS_DELETE_FAILED"


def test_memory_pipeline_failure_reports_outcome_not_exception(monkeypatch):
    from inland_empire.logic.fact_memory import (
        MemoryPipelineOutcome,
        run_post_persist_memory_pipeline,
    )
    from inland_empire.persistence import runtime_store as database

    def _boom(**kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(database, "upsert_memory_checkpoint_for_user_turn", _boom)
    outcome = run_post_persist_memory_pipeline("user-1", 42)
    assert isinstance(outcome, MemoryPipelineOutcome)
    assert outcome.ok is False
    assert outcome.error_code == MEMORY_PIPELINE_FAILED
    assert outcome.error_type == "RuntimeError"


def test_memory_pipeline_noop_path_returns_ok_outcome(monkeypatch):
    from inland_empire.logic.fact_memory import (
        MemoryPipelineOutcome,
        run_post_persist_memory_pipeline,
    )
    from inland_empire.persistence import runtime_store as database

    monkeypatch.setattr(
        database,
        "upsert_memory_checkpoint_for_user_turn",
        lambda **kw: {
            "pending_user_turns": 1,
            "previous_last_user_message_at": None,
            "last_summarized_message_id": None,
        },
    )
    outcome = run_post_persist_memory_pipeline("user-1", 42)
    assert outcome == MemoryPipelineOutcome(ok=True)


def test_readiness_probe_logs_code_and_returns_degraded(tmp_path, caplog):
    from inland_empire.runtime.readiness import _get_runtime_metadata_json

    with caplog.at_level(logging.WARNING):
        result = _get_runtime_metadata_json(
            tmp_path / "no_such_db.db", "embedding_fingerprint"
        )
    assert result is None
    assert any(
        RUNTIME_DATA_UNREADABLE in record.getMessage() for record in caplog.records
    )


class _FakeCollection:
    def add(self, **kwargs):
        pass

    def count(self):
        return 0


class _MissingCollectionClient:
    def get_collection(self, name, **kwargs):
        raise ValueError("Collection does not exist")

    def delete_collection(self, name):
        raise ValueError("Collection does not exist")

    def create_collection(self, **kwargs):
        return _FakeCollection()


class _BrokenClient:
    def get_collection(self, name, **kwargs):
        raise RuntimeError("chroma down")

    def delete_collection(self, name):
        pass

    def create_collection(self, **kwargs):
        return _FakeCollection()


def test_seed_treats_missing_collection_as_normal_not_failure(caplog):
    from inland_empire.logic.thought_reference_seed import rebuild_reference_corpus

    with caplog.at_level(logging.WARNING):
        result = rebuild_reference_corpus(
            _MissingCollectionClient(),
            [],
            embedding_function=None,
            force=True,
        )
    assert result["rebuilt"] is True
    assert result["count"] == 0
    assert caplog.records == []


def test_seed_probe_failure_logs_vector_code(caplog):
    from inland_empire.logic.thought_reference_seed import rebuild_reference_corpus

    with caplog.at_level(logging.WARNING):
        rebuild_reference_corpus(
            _BrokenClient(),
            [],
            embedding_function=None,
            force=True,
        )
    assert any(
        VECTOR_OPERATION_FAILED in record.getMessage() for record in caplog.records
    )
