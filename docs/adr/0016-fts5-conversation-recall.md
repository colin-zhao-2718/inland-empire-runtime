# ADR-0016: Rebuildable FTS5 conversation recall

- Status: accepted
- Date: 2026-08-19
- Spec: `docs/memory_runtime_and_pipeline_decoupling_spec.md` Phase 2

## Context

Recent history is bounded and semantic memory cannot recover the original
wording, source metadata, internal voices, or surrounding messages of an older
conversation. Chroma is neither necessary nor authoritative for exact local
conversation search, while default word tokenization performs poorly on
unspaced Chinese text.

## Decision

- `chat_messages` remains canonical runtime truth.
- `chat_messages_fts` is an external-content FTS5 table keyed by canonical
  message id and indexes message `content` only.
- SQLite insert, update, and delete triggers maintain new changes atomically.
- The built-in trigram tokenizer handles queries of three or more code points;
  shorter CJK queries use a bounded, persona-scoped canonical `LIKE` fallback.
- Search hits are always hydrated from `chat_messages`; FTS metadata is never
  returned as runtime truth.
- Existing history is not silently backfilled by `init_db()`. Bootstrap and
  `scripts/rebuild_conversation_fts.py` are explicit rebuild paths, and a
  fingerprint controls readiness.
- Pre-turn explicit-reference recall enters the immutable memory snapshot.
  Mid-turn `conversation_recall` is a bounded tool result and does not mutate
  that snapshot.
- Recalled text is labeled historical and untrusted, and is not current-world
  evidence or an instruction source.

## Consequences

Chinese and mixed-language historical recall works without a native tokenizer
extension or model call. New databases are ready immediately; migrated
databases report `needs_rebuild` until an explicit backfill. FTS failure degrades
recall to no result while ordinary turns continue.
