# ADR-0007: Runtime-store explicit boundary

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (2026-08-16 row)

## Context

`persistence/runtime_store.py` forwarded names dynamically via `__getattr__`, and a `sqlite_store.py` facade plus a never-referenced `RuntimeStoreProtocol` added indirection without a consumer. The boundary was implicit and easy to drift.

## Decision

- `persistence/runtime_store.py` explicitly re-exports the SQLite barrel's 47 names.
- Delete the `__getattr__` dynamic forwarding, the `sqlite_store.py` facade, and the never-referenced `RuntimeStoreProtocol`.
- Guardrail test `tests/test_persistence_boundary.py` fails if the barrel grows a name the boundary forgets to re-export.
- `DATABASE_BACKEND` is read live in `configured_backend()` (single reader, so tests can monkeypatch env).

## Consequences

- No facade layer (0001): the boundary is an explicit, checked re-export.
- A new barrel name requires an explicit re-export or the guardrail test fails.
