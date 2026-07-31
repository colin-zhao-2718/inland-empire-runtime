import asyncio
import base64
import json
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, unquote, urlparse

import httpx
import requests
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from inland_empire.llm.base import BaseLLMClient
from inland_empire.llm.providers import chat as chat_provider
from inland_empire.observability.trace_logging import (
    llm_trace_logger,
    log_trace,
    tool_trace_logger,
    vector_trace_logger,
)
from inland_empire.settings import (
    CHROMA_PATH,
    LLM_HTTP_TIMEOUT_SECONDS,
    LLM_OPERATION_TIMEOUT_SECONDS,
)

logger = logging.getLogger("InlandEmpire.LLM")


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
            return self._anthropic_payload(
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

    @staticmethod
    def _anthropic_payload(
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        system_parts: list[str] = []
        api_messages: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role") or "user"
            content = message.get("content")
            if role == "system":
                system_parts.append(str(content))
                continue
            api_messages.append(
                {
                    "role": role,
                    "content": ConfiguredLLMClient._anthropic_content(content),
                }
            )

        if response_format and response_format.get("type") in {
            "json_object",
            "json_schema",
        }:
            system_parts.append(
                "Output only valid JSON. No markdown, no extra explanation."
            )

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": api_messages,
        }
        if temperature:
            payload["temperature"] = temperature
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                ConfiguredLLMClient._anthropic_tool_schema(tool) for tool in tools
            ]
            payload["tool_choice"] = {"type": "auto"}
        if stream:
            payload["stream"] = True
        return payload, None

    @staticmethod
    def _anthropic_content(content: Any) -> Any:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    blocks.append({"type": "text", "text": str(block)})
                    continue
                if block.get("type") == "text":
                    blocks.append({"type": "text", "text": str(block.get("text", ""))})
                    continue
                if block.get("type") == "image_url":
                    url = block.get("image_url") or {}
                    raw = url.get("url") if isinstance(url, dict) else ""
                    source = ConfiguredLLMClient._anthropic_image_source(raw)
                    if source:
                        blocks.append({"type": "image", "source": source})
                    continue
                blocks.append({"type": "text", "text": str(block)})
            return blocks
        return str(content)

    @staticmethod
    def _anthropic_image_source(raw_url: str) -> dict[str, Any] | None:
        if not raw_url:
            return None
        if raw_url.startswith("data:") and "," in raw_url:
            header, payload = raw_url.split(",", 1)
            media_type = "image/png"
            if ";" in header:
                media_type = header.split(";", 1)[0].replace("data:", "")
            try:
                return {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.b64decode(payload).hex(),
                }
            except Exception:
                return None
        if raw_url.startswith(("http://", "https://")):
            return {"type": "url", "url": raw_url}
        return None

    @staticmethod
    def _anthropic_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            return {"name": "unknown", "description": "", "input_schema": {}}
        return {
            "name": str(function.get("name") or "unknown"),
            "description": str(function.get("description") or ""),
            "input_schema": function.get("parameters") or {"type": "object"},
        }

    @staticmethod
    def _normalize_anthropic_response(data: dict[str, Any]) -> dict[str, Any]:
        content_blocks = data.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                text_parts.append(str(block.get("text") or ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": json.dumps(
                                block.get("input") or {},
                                ensure_ascii=False,
                            ),
                        },
                    }
                )

        stop_reason = str(data.get("stop_reason") or "")
        if tool_calls:
            finish_reason = "tool_calls"
        elif stop_reason == "max_tokens":
            finish_reason = "length"
        else:
            finish_reason = "stop"

        return {
            "id": str(data.get("id") or ""),
            "object": "chat.completion",
            "model": str(data.get("model") or ""),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "".join(text_parts) or None,
                        "tool_calls": tool_calls or None,
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": data.get("usage"),
        }

    def _workflow_json(self) -> dict[str, Any]:
        workflow_path = chat_provider.workflow_path()
        if workflow_path is None:
            raise ValueError(
                "Missing workflow_path for ComfyUI image generation "
                "(set LLM_IMAGE_WORKFLOW_PATH)."
            )
        if not workflow_path.exists():
            raise FileNotFoundError(
                f"Configured workflow_path does not exist: {workflow_path}"
            )
        data = json.loads(workflow_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            raise ValueError(
                f"Workflow file must contain a JSON object: {workflow_path}"
            )
        return data

    @staticmethod
    def _prompt_node_id(workflow: dict[str, Any]) -> str:
        for node_id, node in workflow.items():
            title = str((node.get("_meta") or {}).get("title") or "").lower()
            if "positive prompt" in title:
                return str(node_id)
        raise ValueError("Could not find the positive prompt node in the workflow JSON")

    @staticmethod
    def _seed_node_id(workflow: dict[str, Any]) -> str:
        for node_id, node in workflow.items():
            if str(node.get("class_type") or "") == "KSampler":
                return str(node_id)
        raise ValueError("Could not find the KSampler node in the workflow JSON")

    def _patched_workflow(self, *, prompt: str, size: str) -> dict[str, Any]:
        workflow = self._workflow_json()
        prompt_node_id = self._prompt_node_id(workflow)
        seed_node_id = self._seed_node_id(workflow)

        workflow[prompt_node_id].setdefault("inputs", {})
        workflow[prompt_node_id]["inputs"]["text"] = prompt

        workflow[seed_node_id].setdefault("inputs", {})
        workflow[seed_node_id]["inputs"]["seed"] = int(
            uuid.uuid4().int % 1_000_000_000_000_000
        )

        if "x" in size:
            width_text, height_text = size.lower().split("x", 1)
            try:
                width = int(width_text)
                height = int(height_text)
            except ValueError:
                return workflow

            for node in workflow.values():
                if str(node.get("class_type") or "") != "EmptySD3LatentImage":
                    continue
                inputs = node.setdefault("inputs", {})
                if "width" in inputs:
                    inputs["width"] = width
                if "height" in inputs:
                    inputs["height"] = height

        return workflow

    @staticmethod
    def _encode_image_bytes(image_bytes: bytes) -> dict[str, Any]:
        return {
            "data": [
                {
                    "b64_json": base64.b64encode(image_bytes).decode("ascii"),
                }
            ]
        }

    def _comfyui_generate_image_once(
        self,
        *,
        prompt: str,
        size: str,
    ) -> dict[str, Any]:
        base_url = chat_provider.image_model_base_url().rstrip("/")
        if not base_url:
            raise ValueError("Missing image_model_base_url for ComfyUI image generation")

        queue_payload = {
            "prompt": self._patched_workflow(prompt=prompt, size=size),
            "client_id": str(uuid.uuid4()),
        }
        queue_response = requests.post(
            f"{base_url}/prompt",
            headers={"Content-Type": "application/json"},
            json=queue_payload,
            timeout=LLM_HTTP_TIMEOUT_SECONDS,
        )
        if queue_response.status_code >= 400:
            raise RuntimeError(
                "ComfyUI image workflow queue error "
                f"{queue_response.status_code}: {queue_response.text}"
            )
        queue_data = queue_response.json()
        prompt_id = str(queue_data.get("prompt_id") or "").strip()
        if not prompt_id:
            raise RuntimeError(
                f"ComfyUI queue response did not return prompt_id: {queue_data}"
            )

        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            history_response = requests.get(f"{base_url}/history/{prompt_id}", timeout=120)
            if history_response.status_code >= 400:
                raise RuntimeError(
                    "ComfyUI image workflow history error "
                    f"{history_response.status_code}: {history_response.text}"
                )
            history_data = history_response.json()
            prompt_history = history_data.get(prompt_id) if isinstance(history_data, dict) else None
            if prompt_history and prompt_history.get("outputs"):
                for output in (prompt_history.get("outputs") or {}).values():
                    images = output.get("images") or []
                    if not images:
                        continue
                    image = images[0]
                    filename = str(image.get("filename") or "").strip()
                    subfolder = str(image.get("subfolder") or "").strip()
                    folder_type = str(image.get("type") or "output").strip()
                    query = (
                        f"filename={quote(filename, safe='')}"
                        f"&subfolder={quote(subfolder, safe='')}"
                        f"&type={quote(folder_type, safe='')}"
                    )
                    image_response = requests.get(
                        f"{base_url}/view?{query}",
                        timeout=120,
                    )
                    if image_response.status_code >= 400:
                        raise RuntimeError(
                            "ComfyUI image workflow fetch error "
                            f"{image_response.status_code}: {image_response.text[:200]}"
                        )
                    return self._encode_image_bytes(image_response.content)
            time.sleep(1.0)

        raise TimeoutError(
            f"Timed out waiting for ComfyUI image result for prompt_id={prompt_id}"
        )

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
            data = self._normalize_anthropic_response(data)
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
        async with httpx.AsyncClient(timeout=LLM_HTTP_TIMEOUT_SECONDS) as client:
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
            data = self._normalize_anthropic_response(data)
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
        async with httpx.AsyncClient(timeout=LLM_HTTP_TIMEOUT_SECONDS) as client:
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

    def generate_image_once(
        self,
        *,
        model: str,
        prompt: str,
        n: int,
        size: str,
        response_format: str,
    ) -> dict[str, Any]:
        if chat_provider.workflow_path() is not None:
            data = self._comfyui_generate_image_once(prompt=prompt, size=size)
            log_trace(
                llm_trace_logger,
                "image_response",
                {
                    "provider": self.provider_name,
                    "model": model,
                    "response": data,
                },
            )
            return data

        if chat_provider.provider_protocol() == chat_provider.PROTOCOL_ANTHROPIC:
            raise ValueError(
                "Anthropic protocol does not support image generation. "
                "Configure a ComfyUI workflow (LLM_IMAGE_WORKFLOW_PATH) or use an "
                "OpenAI-compatible image provider."
            )

        del n, response_format
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "modalities": ["image"],
            "stream": False,
        }
        if size:
            payload["image_config"] = {"size": size}

        log_trace(
            llm_trace_logger,
            "image_request",
            {
                "provider": self.provider_name,
                "model": model,
                "prompt": prompt,
                "size": size,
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
            raise RuntimeError(
                f"{label} image error {response.status_code}: {response.text}"
            )
        data = response.json()
        log_trace(
            llm_trace_logger,
            "image_response",
            {
                "provider": self.provider_name,
                "model": model,
                "status_code": response.status_code,
                "response": data,
            },
        )
        return data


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
                "\n\n--- 极乐迪斯科 原著风格参考 (请模仿此风格与深度) ---\n"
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


def _json_schema_instruction(schema: type[BaseModel]) -> str:
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        "请严格输出 JSON，并且只能输出 JSON，不要 markdown，不要多余解释。"
        f"\nJSON Schema: {schema_json}"
    )


def _structured_response_format(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": True,
            "schema": schema.model_json_schema(),
        },
    }


def _extract_content(response: dict[str, Any]) -> str:
    msg = _extract_choice_message(response)
    return _extract_content_from_message(msg)


def _decode_duckduckgo_href(raw_href: str) -> str:
    if not raw_href:
        return ""
    if raw_href.startswith("//duckduckgo.com/l/?"):
        raw_href = raw_href.replace("//duckduckgo.com", "", 1)
    if raw_href.startswith("http://") or raw_href.startswith("https://"):
        return raw_href
    if raw_href.startswith("/l/?"):
        query = urlparse(raw_href).query
        params = parse_qs(query)
        uddg = params.get("uddg", [""])[0]
        if uddg:
            return unquote(uddg)
    return ""


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
    reraise=True,
)
def _web_search_duckduckgo(query: str, limit: int = 5) -> list[dict[str, str]]:
    """
    Lightweight web search grounding via DuckDuckGo HTML results.
    Returns title/url/snippet list.
    """
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    resp = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (compatible; InlandEmpire/1.0)"},
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Search error {resp.status_code}: {resp.text[:200]}")

    html = resp.text
    raw_results: list[dict[str, str]] = []

    for match in re.finditer(
        r'(?s)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        html,
    ):
        raw_href = match.group(1)
        title_html = match.group(2)
        title = re.sub(r"<.*?>", "", title_html).strip()
        link = _decode_duckduckgo_href(raw_href)
        if not link:
            continue

        tail = html[match.end() : match.end() + 1200]
        snippet_match = re.search(
            r'(?s)<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            tail,
        )
        if not snippet_match:
            snippet_match = re.search(
                r'(?s)<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
                tail,
            )
        snippet = (
            re.sub(r"<.*?>", "", snippet_match.group(1)).strip()
            if snippet_match
            else ""
        )

        raw_results.append({"title": title, "url": link, "snippet": snippet})
        if len(raw_results) >= max(limit * 3, 12):
            break

    reranked = _rerank_results_with_trust(raw_results, query, limit)
    log_trace(
        vector_trace_logger,
        "web_search_grounding",
        {
            "query": query,
            "limit": limit,
            "raw_results": raw_results,
            "reranked_results": reranked,
        },
    )
    return reranked


def _normalize_domain(url: str) -> str:
    try:
        domain = (urlparse(url).netloc or "").lower()
    except Exception:
        return ""
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def _official_domain_candidates(query: str) -> list[str]:
    """
    Infer likely official domains from query keywords and allow manual extension via env.
    """
    keyword_map: dict[str, list[str]] = {
        "openai": ["openai.com", "platform.openai.com"],
        "python": ["python.org", "docs.python.org"],
        "fastapi": ["fastapi.tiangolo.com"],
        "pydantic": ["docs.pydantic.dev", "pydantic.dev"],
        "langchain": ["python.langchain.com", "langchain.com"],
        "langgraph": ["langchain-ai.github.io"],
        "chromadb": ["docs.trychroma.com", "trychroma.com"],
        "duckdb": ["duckdb.org"],
        "sqlite": ["sqlite.org"],
        "deepseek": ["deepseek.com"],
        "qwen": ["qwenlm.github.io", "huggingface.co"],
        "travel": [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
            "reuters.com",
        ],
        "旅游": [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
            "reuters.com",
        ],
        "risk": ["travel.state.gov", "gov.uk", "reuters.com"],
        "安全": ["travel.state.gov", "gov.uk", "reuters.com"],
        "iran": ["travel.state.gov", "gov.uk", "reuters.com"],
        "伊朗": ["travel.state.gov", "gov.uk", "reuters.com"],
    }
    q = query.lower()
    domains: list[str] = []
    for k, values in keyword_map.items():
        if k in q:
            domains.extend(values)

    domains.extend(chat_provider.search_trusted_domains())

    # Dedupe while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for d in domains:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq


def _score_result(
    item: dict[str, str], query: str, official_domains: list[str]
) -> tuple[int, bool]:
    title = (item.get("title") or "").lower()
    snippet = (item.get("snippet") or "").lower()
    url = item.get("url") or ""
    domain = _normalize_domain(url)

    is_official = any(domain == d or domain.endswith(f".{d}") for d in official_domains)
    score = 0
    if is_official:
        score += 1000
    if url.startswith("https://"):
        score += 20
    # Prefer documentation/product pages over social/discussion mirrors when possible.
    if "/docs" in url or "docs." in domain:
        score += 15
    if any(
        domain.endswith(noisy)
        for noisy in [
            "zhihu.com",
            "tripadvisor.com",
            "163.com",
            "sohu.com",
            "parstoday.com",
        ]
    ):
        score -= 80
    if any(token in domain for token in ["blog", "forum", "bbs"]):
        score -= 30
    if any(token in domain for token in ["trip.com", "mafengwo", "travel"]):
        score -= 20
    if domain.endswith(".gov") or ".gov." in domain:
        score += 120
    if any(
        preferred in domain
        for preferred in [
            "travel.state.gov",
            "gov.uk",
            "smartraveller.gov.au",
            "travel.gc.ca",
        ]
    ):
        score += 150
    if "reuters.com" in domain or "apnews.com" in domain or "bbc.com" in domain:
        score += 80
    for token in [t for t in re.split(r"\W+", query.lower()) if len(t) >= 3]:
        if token in title:
            score += 6
        if token in snippet:
            score += 2
        if token in domain:
            score += 4
    return score, is_official


def _source_tier(item: dict[str, str]) -> str:
    url = item.get("url", "")
    domain = _normalize_domain(url)
    if (
        domain.endswith(".gov")
        or ".gov." in domain
        or domain.endswith("gov.uk")
        or domain.endswith("gc.ca")
        or "embassy" in domain
        or "consulate" in domain
    ):
        return "tier1_official"
    if any(
        news_domain in domain
        for news_domain in ["reuters.com", "apnews.com", "bbc.com", "afp.com", "ft.com"]
    ):
        return "tier2_news"
    return "tier3_web"


def _rerank_results_with_trust(
    results: list[dict[str, str]],
    query: str,
    limit: int,
) -> list[dict[str, str]]:
    official_domains = _official_domain_candidates(query)
    scored: list[tuple[int, bool, dict[str, str]]] = []

    seen_url: set[str] = set()
    for item in results:
        url = item.get("url", "").strip()
        if not url or url in seen_url:
            continue
        seen_url.add(url)
        score, is_official = _score_result(item, query, official_domains)
        enriched = dict(item)
        tier = _source_tier(enriched)
        enriched["source_tier"] = tier
        if is_official:
            enriched["source_tag"] = "official"
        if tier == "tier1_official":
            score += 300
        elif tier == "tier2_news":
            score += 180
        scored.append((score, is_official, enriched))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:limit]]


def _format_grounding_context(search_query: str, results: list[dict[str, str]]) -> str:
    if not results:
        return ""
    lines = [f"Search Query: {search_query}", "Web Sources:"]
    for i, item in enumerate(results, start=1):
        title = item.get("title", "").strip()
        url = item.get("url", "").strip()
        snippet = item.get("snippet", "").strip()
        tag = item.get("source_tag", "")
        tier = item.get("source_tier", "tier3_web")
        title_prefix = "[official] " if tag == "official" else ""
        lines.append(f"{i}. {title_prefix}{title} ({tier})")
        lines.append(f"   URL: {url}")
        if snippet:
            lines.append(f"   Snippet: {snippet}")
    return "\n".join(lines)


async def _rewrite_search_query(
    user_message: str, chat_history: list | None = None
) -> str:
    history_text = ""
    if chat_history:
        history_text = "\n".join(
            [
                f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                for msg in chat_history[-4:]
            ]
        )
    rewrite_prompt = (
        "将下面问题重写成一个简洁、独立的搜索关键词。只输出关键词本身。"
        f"\n\n历史:\n{history_text}\n\n问题:\n{user_message}"
    )
    messages = [{"role": "user", "content": rewrite_prompt}]
    try:
        data = await _ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.1,
            max_tokens=64,
            use_fast_first=True,
        )
        rewritten = _extract_content(data).strip().strip("\"'")
        return rewritten or user_message
    except Exception:
        return user_message


async def asearch_web_queries(
    queries: list[str],
    *,
    limit_per_query: int = 5,
    final_limit: int = 8,
) -> dict[str, Any]:
    deduped_queries: list[str] = []
    for query in queries:
        cleaned = (query or "").strip()
        if cleaned and cleaned not in deduped_queries:
            deduped_queries.append(cleaned)

    provider = os.getenv("WEB_SEARCH_PROVIDER", "openrouter").strip().lower()
    merged: list[dict[str, str]] = []
    for query in deduped_queries[:4]:
        try:
            if provider == "openrouter":
                results = await _web_search_openrouter(query, limit_per_query)
            elif provider == "duckduckgo":
                results = await asyncio.to_thread(
                    _web_search_duckduckgo, query, limit_per_query
                )
            else:
                raise ValueError(f"Unsupported WEB_SEARCH_PROVIDER: {provider}")
        except Exception as e:
            logger.warning("Search request failed for query '%s': %s", query, e)
            results = []
        for item in results:
            enriched = dict(item)
            enriched.setdefault("matched_query", query)
            merged.append(enriched)

    all_reranked = _rerank_results_with_trust(
        merged,
        " ".join(deduped_queries),
        max(final_limit, len(merged)),
    )
    reranked = all_reranked[:final_limit]
    log_trace(
        vector_trace_logger,
        "multi_query_grounding",
        {
            "queries": deduped_queries,
            "limit_per_query": limit_per_query,
            "final_limit": final_limit,
            "merged_results": merged,
            "all_reranked_results": all_reranked,
            "reranked_results": reranked,
        },
    )
    return {
        "queries": deduped_queries,
        "provider": provider,
        "results": reranked,
        "all_results": all_reranked,
        "grounding": _format_grounding_context(" | ".join(deduped_queries), reranked),
    }


async def _web_search_openrouter(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Search through OpenRouter's server-side web tool and normalize citations."""
    payload = {
        "model": chat_provider.fast_chat_model(),
        "messages": [
            {
                "role": "user",
                "content": (
                    "Search the web for the following query. Use the web search tool "
                    "and briefly summarize only what the cited sources support.\n\n"
                    f"Query: {query}"
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "engine": os.getenv("OPENROUTER_WEB_ENGINE", "exa"),
                    "max_results": limit,
                    "max_total_results": limit,
                    "max_characters": 2000,
                },
            }
        ],
    }
    async with httpx.AsyncClient(timeout=LLM_HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            chat_provider.chat_url(),
            json=payload,
            headers=chat_provider.auth_headers(),
        )
    if response.status_code >= 400:
        raise RuntimeError(
            f"OpenRouter search error {response.status_code}: {response.text[:200]}"
        )
    data = response.json()
    message = _extract_choice_message(data)
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for annotation in message.get("annotations") or []:
        if annotation.get("type") != "url_citation":
            continue
        citation = annotation.get("url_citation") or {}
        url = str(citation.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "title": str(citation.get("title") or url),
                "url": url,
                "snippet": str(citation.get("content") or "").strip(),
            }
        )
    if not results:
        raise RuntimeError("OpenRouter web search returned no URL citations")
    return _rerank_results_with_trust(results, query, limit)


def _parse_to_schema(raw_text: str, schema: type[BaseModel]) -> dict[str, Any]:
    try:
        return schema.model_validate_json(raw_text).model_dump()
    except Exception:
        parsed = _parse_json_lenient(raw_text)
        if parsed is None:
            return {}
        try:
            return schema.model_validate(parsed).model_dump()
        except Exception as e:
            logger.warning(
                "Schema validation failed for %s: %s | raw=%r",
                schema.__name__,
                e,
                raw_text[:200],
            )
            return {}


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
            timeout=LLM_OPERATION_TIMEOUT_SECONDS,
        )
        return _extract_content(response)
    except Exception as e:
        logger.error(f"LLM API error after retries: {e}")
        return f"[ 信号丢失 ] 潜意识无法回应。({type(e).__name__})"


async def agenerate_response_with_search(
    system_prompt: str,
    user_message: str,
    schema: type[BaseModel] | None = None,
    context: dict | None = None,
    chat_history: list | None = None,
) -> Any:
    """
    Search-grounded generation:
    1) 重写检索词
    2) 联网检索
    3) 把来源注入系统上下文后生成答案
    """
    context_block = _build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    search_query = await _rewrite_search_query(user_message, chat_history)
    try:
        search_results = await asyncio.to_thread(
            _web_search_duckduckgo, search_query, 5
        )
    except Exception as e:
        logger.warning(f"Search request failed: {e}")
        search_results = []

    grounding = _format_grounding_context(search_query, search_results)
    grounded_system = full_system
    if grounding:
        grounded_system += (
            "\n\n--- Web Grounding Context ---\n"
            + grounding
            + "\n\n请优先依据以上来源回答；若来源不足，请明确说明不确定性。"
        )

    messages = [
        {"role": "system", "content": grounded_system},
        {"role": "user", "content": user_message},
    ]

    if schema:
        messages.insert(
            1, {"role": "system", "content": _json_schema_instruction(schema)}
        )
        try:
            data = await _ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.4,
                max_tokens=2048,
                use_fast_first=False,
                response_format=_structured_response_format(schema),
            )
            parsed = _parse_to_schema(_extract_content(data), schema)
            if isinstance(parsed, dict) and search_results:
                parsed.setdefault(
                    "_sources",
                    [
                        {
                            "title": r["title"],
                            "url": r["url"],
                            "tag": r.get("source_tag", ""),
                        }
                        for r in search_results
                    ],
                )
            return parsed
        except Exception as e:
            logger.error(f"Grounded structured generation failed: {e}")
            return {}

    try:
        data = await _ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.7,
            max_tokens=2048,
            use_fast_first=False,
        )
        answer = _extract_content(data)
        if search_results:
            source_lines = "\n".join(
                [
                    f"- [{'official' if item.get('source_tag') == 'official' else 'web'}] "
                    f"{item['title']}: {item['url']}"
                    for item in search_results[:5]
                ]
            )
            return f"{answer}\n\n参考来源:\n{source_lines}"
        return answer
    except Exception as e:
        logger.error(f"Grounded generation failed: {e}")
        return "[ 检索核心已损坏 ] 此时无法连接世界知识网络。"


def _tool_to_openai_schema(tool_obj: Any) -> dict[str, Any]:
    params = {"type": "object", "properties": {}, "required": []}

    if getattr(tool_obj, "args_schema", None):
        try:
            params = tool_obj.args_schema.model_json_schema()
        except Exception:
            pass
    elif hasattr(tool_obj, "args") and isinstance(tool_obj.args, dict):
        props = {}
        for key, spec in tool_obj.args.items():
            anno = "string"
            if isinstance(spec, dict) and "type" in spec:
                anno = spec["type"]
            props[key] = {"type": anno}
        params = {
            "type": "object",
            "properties": props,
            "required": list(props.keys()),
        }

    return {
        "type": "function",
        "function": {
            "name": tool_obj.name,
            "description": tool_obj.description or "",
            "parameters": params,
        },
    }


async def agenerate_with_tools(
    system_prompt: str,
    user_message: str,
    tools: list,
    schema: type[BaseModel] | None = None,
    context: dict | None = None,
    chat_history: list | None = None,
    use_fast_first: bool = False,
) -> Any:
    context_block = _build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    tool_map = {t.name: t for t in tools}
    openai_tools = [_tool_to_openai_schema(t) for t in tools]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    try:
        first = await _ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=use_fast_first,
            tools=openai_tools,
        )
        msg = _extract_choice_message(first)
        tool_calls = msg.get("tool_calls") or []

        if tool_calls:
            messages.append(msg)
            logger.info(f"🛠️ [Tool Call] 模型请求调用: {tool_calls}")

            for call in tool_calls:
                fn = call.get("function", {})
                tool_name = fn.get("name")
                tool_obj = tool_map.get(tool_name)
                if not tool_obj:
                    continue

                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else (raw_args or {})
                    )
                except Exception:
                    parsed_args = {}

                logger.info("Invoking tool '%s' with args: %s", tool_name, parsed_args)
                log_trace(
                    tool_trace_logger,
                    "tool_invocation",
                    {
                        "tool_name": tool_name,
                        "arguments": parsed_args,
                        "llm_messages": messages,
                    },
                )
                try:
                    tool_result = tool_obj.invoke(parsed_args)
                except Exception as e:
                    tool_result = f"Tool execution error: {e}"
                logger.info("Tool '%s' result: %s", tool_name, str(tool_result)[:500])
                log_trace(
                    tool_trace_logger,
                    "tool_result",
                    {
                        "tool_name": tool_name,
                        "arguments": parsed_args,
                        "result": str(tool_result),
                    },
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "name": tool_name,
                        "content": str(tool_result),
                    }
                )

        if schema:
            messages.append(
                {"role": "system", "content": _json_schema_instruction(schema)}
            )
            final_data = await _ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=use_fast_first,
                response_format=_structured_response_format(schema),
            )
            return _parse_to_schema(_extract_content(final_data), schema)

        final_data = await _ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=use_fast_first,
        )
        content = _extract_content(final_data)
        if not content or len(content.strip()) < 2:
            messages.append(
                {
                    "role": "system",
                    "content": "请根据计算结果，用你冰冷的语气给出最终结论。",
                }
            )
            final_data = await _ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=use_fast_first,
            )
            content = _extract_content(final_data)
        return content

    except Exception as e:
        logger.error(f"Tool generation failed: {e}")
        return (
            {} if schema else f"[ 逻辑外脑已离线 ] 计算链路中断。({type(e).__name__})"
        )


async def agenerate_structured(
    system_prompt: str,
    user_message: str,
    schema: type[BaseModel],
    context: dict | None = None,
    chat_history: list | None = None,
    use_fast_first: bool = False,
    temperature: float = 0.8,
    max_tokens: int = 2048,
) -> Any:
    context_block = _build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    messages = [
        {"role": "system", "content": full_system},
        {"role": "system", "content": _json_schema_instruction(schema)},
        {"role": "user", "content": user_message},
    ]

    async def invoke_and_validate() -> dict[str, Any]:
        chain = _client.model_chain(use_fast_first=use_fast_first)
        # A non-empty but truncated JSON completion is a model failure too. Give
        # the schema-capable first model one clean retry before changing models.
        attempts = [chain[0], *chain]
        last_error: Exception | None = None
        for model in attempts:
            try:
                response = await _acall_chat_once(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=_structured_response_format(schema),
                )
                _require_usable_chat_response(response, model=model)
                parsed = _parse_to_schema(_extract_content(response), schema)
                if parsed:
                    return parsed
                raise RuntimeError(
                    f"{model} returned content that failed {schema.__name__} validation"
                )
            except Exception as exc:
                last_error = exc
                logger.warning("Structured model fallback: %s: %s", model, exc)
        raise RuntimeError(f"All structured chat attempts failed: {last_error}")

    try:
        return await asyncio.wait_for(
            invoke_and_validate(), timeout=LLM_OPERATION_TIMEOUT_SECONDS
        )

    except Exception as e:
        logger.error(f"Structured generation failed: {e}")
        return {}


async def astream_response(
    system_prompt: str,
    user_message: str,
    context: dict | None = None,
):
    """
    True streaming via the configured chat provider's SSE endpoint.
    """
    context_block = _build_context_block(context, user_message, chat_history=None)
    full_system = system_prompt.strip() + context_block
    messages = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    last_error: Exception | None = None
    for model in _client.model_chain(use_fast_first=False):
        try:
            async for token in _client.stream_chat(
                model=model,
                messages=messages,
                temperature=0.9,
                max_tokens=2048,
            ):
                yield token
            return
        except Exception as e:
            last_error = e
            logger.warning(
                f"Streaming fallback: {model} failed, trying next model. Error: {e}"
            )

    logger.error(f"Streaming error: {last_error}")
    yield f"[ 信号干扰 ] {str(last_error)}"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def generate_thought_image(detailed_prompt: str, output_path: str) -> str:
    """
    Generate a Disco Elysium-style thought image through the configured image model.
    """
    try:
        style_prefix = (
            "In the distinct Expressionist oil painting style of Disco Elysium. "
            "Visible, chaotic brushstrokes, heavy texture, conceptual art. "
            "AVOID photorealism, avoid 3D rendering, avoid clean lines, avoid digital polish. "
        )
        final_prompt = f"{style_prefix}{detailed_prompt}"

        data = _client.generate_image_once(
            model=chat_provider.image_model(),
            prompt=final_prompt,
            n=1,
            size="768x1024",
            response_format="b64_json",
        )
        image_bytes: bytes | None = None

        if data.get("data") and isinstance(data["data"], list):
            first = data["data"][0]
            b64_data = first.get("b64_json") or first.get("image_base64")
            image_url = first.get("url")
            if b64_data:
                image_bytes = base64.b64decode(b64_data)
            elif image_url:
                img_resp = requests.get(image_url, timeout=120)
                if img_resp.status_code < 400:
                    image_bytes = img_resp.content

        if not image_bytes and data.get("images") and isinstance(data["images"], list):
            candidate = data["images"][0]
            if isinstance(candidate, str):
                image_bytes = base64.b64decode(candidate)

        if not image_bytes:
            choices = data.get("choices") or []
            if choices:
                message = choices[0].get("message", {}) or {}
                for image in message.get("images") or []:
                    image_url = image.get("image_url") or image.get("imageUrl") or {}
                    raw_url = image_url.get("url") if isinstance(image_url, dict) else ""
                    if not raw_url:
                        continue
                    if raw_url.startswith("data:") and "," in raw_url:
                        image_bytes = base64.b64decode(raw_url.split(",", 1)[1])
                        break
                    if raw_url.startswith(("http://", "https://")):
                        img_resp = requests.get(raw_url, timeout=120)
                        if img_resp.status_code < 400:
                            image_bytes = img_resp.content
                            break

        if image_bytes:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(image_bytes)
            return output_path

        logger.error(f"Image response format unexpected: {data}")
        return ""

    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        return ""


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=10))
def check_llm_health() -> bool:
    """
    Very fast ping to verify LLM is working.
    """
    try:
        messages = [{"role": "user", "content": "Ping. Reply only with 'Pong'."}]
        response = _invoke_chat_with_fallback(
            messages=messages,
            temperature=0,
            max_tokens=16,
            use_fast_first=True,
        )
        content = _extract_content(response)
        return "pong" in content.lower()
    except Exception as e:
        logger.error(f"LLM health check failed: {e}")
        return False


def get_embeddings():
    from inland_empire.llm.local_embedding import get_local_embedding_function

    return get_local_embedding_function()


def get_chroma_embedding_function():
    from inland_empire.llm.local_embedding import get_local_embedding_function

    return get_local_embedding_function()


def extract_structured(
    prompt: str, text: str, schema: type[BaseModel] | None = None
) -> Any:
    """
    Use LLM to extract structured JSON data from text.
    If schema is provided, validate against schema.
    """
    full_user = (prompt or "") + (text or "")
    try:
        if schema:
            messages = [
                {"role": "system", "content": _json_schema_instruction(schema)},
                {"role": "user", "content": full_user},
            ]
            response = _invoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=True,
                response_format=_structured_response_format(schema),
            )
            return _parse_to_schema(_extract_content(response), schema)

        messages = [{"role": "user", "content": full_user}]
        response = _invoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=True,
        )
        raw = _extract_content(response)
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1])
        return _parse_json_lenient(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse LLM JSON output: {e}")
        return []
    except Exception as e:
        logger.error(f"Structured extraction failed: {e}")
        return []


async def aextract_structured(
    prompt: str, text: str, schema: type[BaseModel] | None = None
) -> Any:
    """Async extract structured JSON. If schema is provided, validates output."""
    full_user = (prompt or "") + (text or "")
    try:
        if schema:
            messages = [
                {"role": "system", "content": _json_schema_instruction(schema)},
                {"role": "user", "content": full_user},
            ]
            response = await asyncio.wait_for(
                _ainvoke_chat_with_fallback(
                    messages=messages,
                    temperature=0.2,
                    max_tokens=2048,
                    use_fast_first=True,
                    response_format=_structured_response_format(schema),
                ),
                timeout=LLM_OPERATION_TIMEOUT_SECONDS,
            )
            return _parse_to_schema(_extract_content(response), schema)

        messages = [{"role": "user", "content": full_user}]
        response = await asyncio.wait_for(
            _ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=True,
            ),
            timeout=LLM_OPERATION_TIMEOUT_SECONDS,
        )
        raw = _extract_content(response)
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1])
        return _parse_json_lenient(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse LLM JSON output: {e}")
        return []
    except Exception as e:
        logger.error(f"Structured extraction failed: {e}")
        return []


def _parse_json_lenient(raw: str) -> Any:
    """Try standard JSON first, then apply common fixes for LLM output quirks."""
    if not raw:
        return None

    raw = raw.strip().lstrip("\ufeff")

    import re

    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if json_match:
        raw = json_match.group(1).strip()

    if not (raw.endswith("}") or raw.endswith("]")):
        logger.warning(
            f"🩹 [JSON Fixer] 检测到截断，尝试强制闭合... 原始结尾: {raw[-20:]}"
        )
        brace_count = raw.count("{") - raw.count("}")
        bracket_count = raw.count("[") - raw.count("]")
        if brace_count > 0:
            raw += "}" * brace_count
        if bracket_count > 0:
            raw += "]" * bracket_count

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fixed = raw
    fixed = re.sub(r"(['])(\w+)(['])\s*:", r'"\\2":', fixed)
    fixed = re.sub(r",\s*([}\]])", r"\\1", fixed)
    fixed = "".join(c for c in fixed if ord(c) >= 32)

    try:
        return json.loads(fixed)
    except Exception as e:
        logger.error(
            f"❌ 深度解析 JSON 失败: {e} | 文本摘要: {raw[:100]}...{raw[-50:]}"
        )
        return None
