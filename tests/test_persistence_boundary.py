"""Guardrails for the persistence boundary.

These tests pin the *shape* of the seam, not its behavior: `runtime_store`
must re-export the SQLite barrel explicitly (no `__getattr__` forwarding, no
facade layer), so the interface stays visible to type checkers, grep, and IDE
navigation. If the barrel grows a new public name, the parity test here fails
until `runtime_store` re-exports it deliberately.
"""

from inland_empire.persistence import runtime_store, sqlite


def test_runtime_store_has_no_dynamic_forwarding():
    assert runtime_store.__dict__.get("__getattr__") is None


def test_runtime_store_explicitly_reexports_whole_sqlite_barrel():
    missing = [name for name in sqlite.__all__ if not hasattr(runtime_store, name)]
    assert not missing, f"runtime_store missing explicit re-exports: {missing}"


def test_get_store_returns_the_sqlite_package_directly():
    # the facade layer is gone: the store is the implementation package itself
    store = runtime_store.get_store()
    assert store.__name__ == "inland_empire.persistence.sqlite"
