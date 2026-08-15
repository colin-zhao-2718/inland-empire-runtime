import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from inland_empire.config import (
    llm_http_timeout_seconds,
    llm_operation_timeout_seconds,
)
from inland_empire.llm.base import BaseLLMClient
from inland_empire.llm.providers import chat as chat_provider
from inland_empire.llm.providers.anthropic import (
    build_anthropic_payload,
    normalize_anthropic_response,
)
from inland_empire.observability.trace_logging import (
    llm_trace_logger,
    log_trace,
    vector_trace_logger,
)
from inland_empire.settings import CHROMA_PATH

logger = logging.getLogger(__name__)


class ConfiguredLLMClient(BaseLLMClient):
    @property
    def provider_name(self) -> str:
        return chat_provider.provider_name()

    def model_chain(self, use_fast_first: bool = False) -> list[str]:
        return chat_provider.model_chain(use_fast_first=use_fast_first)

    def _chat_endpoint(self) -> tuple[str, dict[str, str], str]:
        return (
            chat_provider.chat_url(),
            chat_provider.auth_headers(),
            chat_provider.provider_label(),
        )

    def _chat_payload(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC:
            return build_anthropic_payload(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                response_format=response_format,
                stream=stream,
            )

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
            if chat_provider.provider_name() == "openrouter":
                payload["provider"] = {"require_parameters": True}
        reasoning = chat_provider.reasoning_for_model(model)
        if reasoning:
            payload["reasoning"] = reasoning
        return payload, reasoning

    def chat_once(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        call_id = uuid.uuid4().hex
        payload, reasoning = self._chat_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
        )

        log_trace(
            llm_trace_logger,
            "chat_request",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "tools": tools or [],
                "response_format": response_format,
                "reasoning": reasoning,
                "messages": messages,
            },
        )

        url, headers, label = self._chat_endpoint()
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=120,
        )
        if response.status_code >= 400:
            log_trace(
                llm_trace_logger,
                "chat_error",
                {
                    "call_id": call_id,
                    "provider": self.provider_name,
                    "model": model,
                    "status_code": response.status_code,
                    "response_text": response.text,
                },
            )
            raise RuntimeError(
                f"{label} chat error {response.status_code}: {response.text}"
            )
        data = response.json()
        if chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC:
            data = normalize_anthropic_response(data)
        log_trace(
            llm_trace_logger,
            "chat_response",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "status_code": response.status_code,
                "response": data,
            },
        )
        return data

    async def achat_once(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        call_id = uuid.uuid4().hex
        payload, reasoning = self._chat_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
        )

        log_trace(
            llm_trace_logger,
            "chat_request",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "tools": tools or [],
                "response_format": response_format,
                "reasoning": reasoning,
                "messages": messages,
            },
        )

        url, headers, label = self._chat_endpoint()
        async with httpx.AsyncClient(timeout=llm_http_timeout_seconds()) as client:
            response = await client.post(url, headers=headers, json=payload)
        if response.status_code >= 400:
            log_trace(
                llm_trace_logger,
                "chat_error",
                {
                    "call_id": call_id,
                    "provider": self.provider_name,
                    "model": model,
                    "status_code": response.status_code,
                    "response_text": response.text,
                },
            )
            raise RuntimeError(
                f"{label} chat error {response.status_code}: {response.text}"
            )
        data = response.json()
        if chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC:
            data = normalize_anthropic_response(data)
        log_trace(
            llm_trace_logger,
            "chat_response",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "status_code": response.status_code,
                "response": data,
            },
        )
        return data

    async def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        call_id = uuid.uuid4().hex
        payload, reasoning = self._chat_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        log_trace(
            llm_trace_logger,
            "stream_chat_start",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning": reasoning,
                "messages": messages,
            },
        )
        streamed_chars = 0
        url, headers, label = self._chat_endpoint()
        is_anthropic = (
            chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC
        )
        async with httpx.AsyncClient(timeout=llm_http_timeout_seconds()) as client:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    text = await response.aread()
                    log_trace(
                        llm_trace_logger,
                        "stream_chat_error",
                        {
                            "call_id": call_id,
                            "provider": self.provider_name,
                            "model": model,
                            "status_code": response.status_code,
                            "response_text": text.decode(errors="ignore"),
                        },
                    )
                    raise RuntimeError(
                        f"{label} stream error {response.status_code}: "
                        f"{text.decode(errors='ignore')[:200]}"
                    )
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if is_anthropic:
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if not chunk:
                            continue
                        try:
                            obj = json.loads(chunk)
                        except Exception:
                            continue
                        if obj.get("type") != "content_block_delta":
                            continue
                        delta = obj.get("delta") or {}
                        if delta.get("type") != "text_delta":
                            continue
                        token = delta.get("text")
                        if token:
                            streamed_chars += len(token)
                            yield token
                    else:
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            return
                        try:
                            obj = json.loads(chunk)
                        except Exception:
                            continue
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        token = delta.get("content")
                        if token:
                            streamed_chars += len(token)
                            yield token
        log_trace(
            llm_trace_logger,
            "stream_chat_complete",
            {
                "call_id": call_id,
                "provider": self.provider_name,
                "model": model,
                "streamed_chars": streamed_chars,
            },
        )


_client = ConfiguredLLMClient()


def _extract_content_from_message(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_choice_message(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"LLM provider returned no choices: {data}")
    return choices[0].get("message", {}) or {}


def _build_context_block(
    context: dict | None, user_message: str, chat_history: list | None = None
) -> str:
    """Helper to build a consistent context block for all generation methods."""
    parts = []
    grounded_mode = bool(context and context.get("response_mode") == "grounded")

    if chat_history:
        history_lines = []
        for msg in chat_history[-8:]:
            if grounded_mode and msg["role"] != "user":
                continue
            role = "YOU" if msg["role"] == "user" else "NARRATOR"
            history_lines.append(f"[{role}]: {msg['content']}")

        if history_lines:
            parts.append("【短期记忆 (最近对话回忆)】\n" + "\n".join(history_lines))

    if not context:
        if parts:
            return "\n\n--- Session Context ---\n" + "\n".join(parts)
        return ""

    if "state" in context:
        parts.append(f"Current Agent State: {context['state']}")

    if "observations" in context and context["observations"]:
        parts.append(f"【其他感官/技能当前的实时观察】:\n{context['observations']}")

    if "memories" in context and context["memories"]:
        memory_str = ", ".join(
            f"{m.entity} (emotion: {m.emotion}, significance: {m.significance})"
            for m in context["memories"]
        )
        parts.append(f"Detected Memory Fragments: {memory_str}")

    if "recalled_memories" in context and context["recalled_memories"]:
        recall_lines = []
        for rm in context["recalled_memories"]:
            recall_lines.append(
                f'  - "{rm["content"]}" (entities: {rm["entities"]}, '
                f"emotion: {rm['emotion']}, relevance: {rm['relevance']})"
            )
        parts.append("Recalled Past Memories:\n" + "\n".join(recall_lines))

    if "graph_summary" in context and context["graph_summary"]:
        parts.append(context["graph_summary"])

    context_block = ""
    if parts:
        context_block = "\n\n--- Session Context ---\n" + "\n".join(parts)

    lore_ctx = ""
    if not context or not context.get("disable_lore_context"):
        lore_ctx = _get_lore_context(user_message)
    if lore_ctx:
        context_block += lore_ctx

    return context_block


def _get_lore_context(query: str, limit: int = 2) -> str:
    """Query the skill_dialogues collection for flavor text to inject into the prompt."""
    try:
        import chromadb

        from inland_empire.llm.local_embedding import get_local_embedding_function

        client = chromadb.PersistentClient(path=str(CHROMA_PATH))

        embed_fn = get_local_embedding_function()

        try:
            collection = client.get_collection(name="skill_dialogues")
        except ValueError:
            return ""

        raw_vec = embed_fn.embed_query(query)

        results = collection.query(
            query_embeddings=[raw_vec],
            n_results=limit,
        )
        log_trace(
            vector_trace_logger,
            "lore_context_query",
            {
                "query": query,
                "collection": "skill_dialogues",
                "n_results": limit,
                "documents": results.get("documents", [[]])[0] if results else [],
                "metadatas": results.get("metadatas", [[]])[0] if results else [],
                "distances": results.get("distances", [[]])[0] if results else [],
            },
        )

        if results and results.get("documents") and results["documents"][0]:
            parts = []
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                parts.append(
                    f"范例{i + 1}: (类似情境: {doc[:100]}...) -> 技能响应: {meta.get('dialogue', '')}"
                )

            lore_texts = "\n".join(parts)
            return (
                "\n\n--- 内心独白风格参考 (请模仿此风格与深度) ---\n"
                f"{lore_texts}\n"
            )
    except Exception as e:
        logger.warning(f"Failed to fetch lore context: {e}")
    return ""


@retry(stop=stop_after_attempt(1), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_chat_once(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _client.chat_once(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
        response_format=response_format,
    )


@retry(stop=stop_after_attempt(1), wait=wait_exponential(multiplier=1, min=1, max=8))
async def _acall_chat_once(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return await _client.achat_once(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
        response_format=response_format,
    )


def _invoke_chat_with_fallback(
    *,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int = 2048,
    use_fast_first: bool = False,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for model in _client.model_chain(use_fast_first=use_fast_first):
        try:
            response = _call_chat_once(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                response_format=response_format,
            )
            _require_usable_chat_response(response, model=model)
            return response
        except Exception as e:
            last_error = e
            logger.warning(
                f"Model fallback: {model} 调用失败，尝试下一个模型。错误: {e}"
            )

    raise RuntimeError(f"所有 chat 模型均失败: {last_error}")


async def _ainvoke_chat_with_fallback(
    *,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int = 2048,
    use_fast_first: bool = False,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for model in _client.model_chain(use_fast_first=use_fast_first):
        try:
            response = await _acall_chat_once(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                response_format=response_format,
            )
            _require_usable_chat_response(response, model=model)
            return response
        except Exception as e:
            last_error = e
            logger.warning(
                f"Async model fallback: {model} 调用失败，尝试下一个模型。错误: {e}"
            )

    raise RuntimeError(f"所有 chat 模型均失败: {last_error}")


def _require_usable_chat_response(response: dict[str, Any], *, model: str) -> None:
    """Reject HTTP-200 completions that contain neither content nor tool calls.

    Some reasoning models can exhaust ``max_tokens`` on hidden reasoning and
    return ``finish_reason=length`` with ``content=null``.  Treating that as a
    success prevents the configured fallback model from ever running.
    """
    message = _extract_choice_message(response)
    if _extract_content_from_message(message) or message.get("tool_calls"):
        return
    choice = (response.get("choices") or [{}])[0]
    finish_reason = str(choice.get("finish_reason") or "unknown")
    raise ValueError(
        f"Model {model} returned no usable content "
        f"(finish_reason={finish_reason})"
    )


def _extract_content(response: dict[str, Any]) -> str:
    msg = _extract_choice_message(response)
    return _extract_content_from_message(msg)


def generate_response(
    system_prompt: str,
    user_message: str,
    context: dict | None = None,
    chat_history: list | None = None,
) -> str:
    context_block = _build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    messages = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    try:
        response = _invoke_chat_with_fallback(
            messages=messages,
            temperature=0.9,
            max_tokens=2048,
            use_fast_first=False,
        )
        return _extract_content(response)
    except Exception as e:
        logger.error(f"LLM API error after retries: {e}")
        return f"[ 信号丢失 ] 潜意识无法回应。原因: {str(e)}"


async def agenerate_response(
    system_prompt: str,
    user_message: str,
    context: dict | None = None,
    chat_history: list | None = None,
    use_fast_first: bool = False,
) -> str:
    context_block = _build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    messages = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    try:
        response = await asyncio.wait_for(
            _ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.9,
                max_tokens=2048,
                use_fast_first=use_fast_first,
            ),
            timeout=llm_operation_timeout_seconds(),
        )
        return _extract_content(response)
    except Exception as e:
        logger.error(f"LLM API error after retries: {e}")
        return f"[ 信号丢失 ] 潜意识无法回应。({type(e).__name__})"
