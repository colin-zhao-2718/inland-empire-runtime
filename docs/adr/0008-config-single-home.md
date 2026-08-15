# ADR-0008: Config single home

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (2026-08-16 row)

## Context

Env reading and coercion were scattered across modules, making configuration hard to audit and test. Config needs one home with a live-read contract.

## Decision

- All env reading/coercion lives in `src/inland_empire/config.py` (per-call getters, no caching — tests monkeypatch env at runtime).
- `ENV_CATALOG` is the inventory; `docs/env_config.md` is generated from it.
- `validate_all()` fails loud at CLI/GUI startup.
- Provider JSON secrets prefer `api_key_env` env references over inline keys.
- `DATABASE_BACKEND` stays the single live reader in runtime_store (0007); LLM provider resolution stays in `llm/providers/chat.py` (owner-marked in the catalog).

## Consequences

- Pydantic models were deliberately NOT used for the Config object: per-call live reads are the behavioral contract.
- Typed coercion helpers raise `ConfigError` on invalid values, except where legacy fallback behavior is pinned by tests.
