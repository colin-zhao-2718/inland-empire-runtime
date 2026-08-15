import asyncio
import json
import logging
from typing import Any

from pydantic import BaseModel

from inland_empire.config import llm_operation_timeout_seconds
from inland_empire.llm import transport
from inland_empire.observability.trace_logging import log_trace, tool_trace_logger

logger = logging.getLogger(__name__)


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
            response = transport._invoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=True,
                response_format=_structured_response_format(schema),
            )
            return _parse_to_schema(transport._extract_content(response), schema)

        messages = [{"role": "user", "content": full_user}]
        response = transport._invoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=True,
        )
        raw = transport._extract_content(response)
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
                transport._ainvoke_chat_with_fallback(
                    messages=messages,
                    temperature=0.2,
                    max_tokens=2048,
                    use_fast_first=True,
                    response_format=_structured_response_format(schema),
                ),
                timeout=llm_operation_timeout_seconds(),
            )
            return _parse_to_schema(transport._extract_content(response), schema)

        messages = [{"role": "user", "content": full_user}]
        response = await asyncio.wait_for(
            transport._ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=True,
            ),
            timeout=llm_operation_timeout_seconds(),
        )
        raw = transport._extract_content(response)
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
    context_block = transport._build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    messages = [
        {"role": "system", "content": full_system},
        {"role": "system", "content": _json_schema_instruction(schema)},
        {"role": "user", "content": user_message},
    ]

    async def invoke_and_validate() -> dict[str, Any]:
        chain = transport._client.model_chain(use_fast_first=use_fast_first)
        # A non-empty but truncated JSON completion is a model failure too. Give
        # the schema-capable first model one clean retry before changing models.
        attempts = [chain[0], *chain]
        last_error: Exception | None = None
        for model in attempts:
            try:
                response = await transport._acall_chat_once(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=_structured_response_format(schema),
                )
                transport._require_usable_chat_response(response, model=model)
                parsed = _parse_to_schema(transport._extract_content(response), schema)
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
            invoke_and_validate(), timeout=llm_operation_timeout_seconds()
        )

    except Exception as e:
        logger.error(f"Structured generation failed: {e}")
        return {}


async def agenerate_with_tools(
    system_prompt: str,
    user_message: str,
    tools: list,
    schema: type[BaseModel] | None = None,
    context: dict | None = None,
    chat_history: list | None = None,
    use_fast_first: bool = False,
) -> Any:
    context_block = transport._build_context_block(context, user_message, chat_history)
    full_system = system_prompt.strip() + context_block

    tool_map = {t.name: t for t in tools}
    openai_tools = [_tool_to_openai_schema(t) for t in tools]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    try:
        first = await transport._ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=use_fast_first,
            tools=openai_tools,
        )
        msg = transport._extract_choice_message(first)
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
            final_data = await transport._ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=use_fast_first,
                response_format=_structured_response_format(schema),
            )
            return _parse_to_schema(transport._extract_content(final_data), schema)

        final_data = await transport._ainvoke_chat_with_fallback(
            messages=messages,
            temperature=0.2,
            max_tokens=2048,
            use_fast_first=use_fast_first,
        )
        content = transport._extract_content(final_data)
        if not content or len(content.strip()) < 2:
            messages.append(
                {
                    "role": "system",
                    "content": "请根据计算结果，用你冰冷的语气给出最终结论。",
                }
            )
            final_data = await transport._ainvoke_chat_with_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
                use_fast_first=use_fast_first,
            )
            content = transport._extract_content(final_data)
        return content

    except Exception as e:
        logger.error(f"Tool generation failed: {e}")
        return (
            {} if schema else f"[ 逻辑外脑已离线 ] 计算链路中断。({type(e).__name__})"
        )
