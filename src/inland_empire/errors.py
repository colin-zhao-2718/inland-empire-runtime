"""Stable machine-routable error taxonomy.

One home for error codes so logs, retries, and tests route on a code instead
of parsing messages. New failure modes get a constant here, not an ad-hoc
string. Leaf module: it must not import other inland_empire modules.
"""

from __future__ import annotations


class InlandEmpireError(Exception):
    """Base for errors carrying a stable machine code.

    ``code`` is stable across releases (tests may assert on it); ``message``
    is human-facing and may change.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.cause = cause

    def __str__(self) -> str:
        if self.cause is None:
            return f"[{self.code}] {self.message}"
        return (
            f"[{self.code}] {self.message} "
            f"(caused by {type(self.cause).__name__}: {self.cause})"
        )


# Runtime data — SQLite / readiness probes degraded (best-effort reads).
RUNTIME_DATA_UNREADABLE = "RUNTIME_DATA_UNREADABLE"

# Vector layer — Chroma operations that fell back or failed.
VECTOR_OPERATION_FAILED = "VECTOR_OPERATION_FAILED"

# Reference corpus seeding — rebuild steps that failed but are retryable.
REFERENCE_CORPUS_DELETE_FAILED = "REFERENCE_CORPUS_DELETE_FAILED"

# Memory pipeline — post-persist best-effort pipeline (must never break a
# turn save; reported as an orthogonal outcome, not an exception).
MEMORY_PIPELINE_FAILED = "MEMORY_PIPELINE_FAILED"
