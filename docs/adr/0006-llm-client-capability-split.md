# ADR-0006: LLM client capability split

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (2026-08-16 row)

## Context

`llm/client.py` had grown into a 2083-line god-module mixing chat transport, structured extraction, provider adaptation, search, grounding, and image generation. The concerns share no capability seam.

## Decision

- Split along capability seams into `llm/transport.py` (chat transport + `_client` singleton + facade functions), `llm/structured.py` (structured extraction + tool calling), `llm/providers/anthropic.py` (provider adapter), `tools/web_search.py` (search transport + `asearch_web_queries` facade), `logic/grounding.py` (pure trust reranking, no I/O), and `logic/generate_thought_images.py` (image generation).
- Big-bang: no compatibility shims; facade function signatures preserved.
- Tests patch the singleton via module attribute (`transport._client`).
- Removed dead code (`check_llm_health`, embedding pass-throughs, three caller-less search/stream functions).

## Consequences

- Facade functions are the call surface; the `_client` singleton is patchable via module attribute.
- Provider protocol translation lives behind the transport, not inside it.
