"""Anthropic Messages API adapter: payload building and response normalization."""

import base64
import json
from typing import Any


def build_anthropic_payload(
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
                "content": anthropic_content(content),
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
            anthropic_tool_schema(tool) for tool in tools
        ]
        payload["tool_choice"] = {"type": "auto"}
    if stream:
        payload["stream"] = True
    return payload, None


def anthropic_content(content: Any) -> Any:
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
                source = anthropic_image_source(str(raw) if raw else "")
                if source:
                    blocks.append({"type": "image", "source": source})
                continue
            blocks.append({"type": "text", "text": str(block)})
        return blocks
    return str(content)


def anthropic_image_source(raw_url: str) -> dict[str, Any] | None:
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


def anthropic_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function") if isinstance(tool, dict) else None
    if not isinstance(function, dict):
        return {"name": "unknown", "description": "", "input_schema": {}}
    return {
        "name": str(function.get("name") or "unknown"),
        "description": str(function.get("description") or ""),
        "input_schema": function.get("parameters") or {"type": "object"},
    }


def normalize_anthropic_response(data: dict[str, Any]) -> dict[str, Any]:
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
