"""
Shared HTTP adapter helpers.

Thin adapters (CLI ``serve``, future servers) must not re-implement observation
orchestration or voice shaping. ``observe_for_adapter`` runs the engine through
``AgentRuntime`` with a request-id trace token and an optional image
description; ``voices_payload`` flattens an ``ObservationResult`` into the
compact voice list the browser extension consumes; ``censor_text`` applies the
social-media word filter. CORS and JSON-writing stay local to each server where
their headers/encodings differ.
"""

from __future__ import annotations

import base64
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from inland_empire.agent import ObservationResult
from inland_empire.llm.providers import chat as llm_provider
from inland_empire.observability.trace_logging import (
    llm_trace_logger,
    log_trace,
    reset_request_id,
    set_request_id,
)
from inland_empire.utils.formatters import skill_display_name

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vision helpers — describe images before the cognitive pipeline
# ---------------------------------------------------------------------------


async def image_to_text(image_path: str) -> str:
    """Describe an image using the configured provider's vision model.

    Returns a short Chinese description suitable as context for the
    cognitive pipeline, or an empty string on failure.
    """
    path = Path(image_path).expanduser()
    if not path.exists():
        logger.error("Image not found: %s", path)
        return ""

    try:
        image_bytes = path.read_bytes()
        b64_data = base64.b64encode(image_bytes).decode()
        ext = path.suffix.lower().lstrip(".")
        media_type = (
            f"image/{ext}"
            if ext in ("png", "jpg", "jpeg", "webp", "gif")
            else "image/png"
        )
    except Exception as exc:
        logger.error("Failed to read image %s: %s", path, exc)
        return ""

    model = llm_provider.vision_model()
    prompt = (
        "用中文回答。如果图中有任何文字（游戏界面、UI、截图文字、标语），"
        "请逐字完整转录，不要省略。然后简要描述场景、人物和情绪。不要评价。"
    )
    payload = _vision_payload(
        model=model,
        prompt=prompt,
        image_data=f"data:{media_type};base64,{b64_data}",
        max_tokens=400,
    )
    call_id = uuid.uuid4().hex
    log_trace(
        llm_trace_logger,
        "vision_request",
        {
            "call_id": call_id,
            "provider": llm_provider.provider_name(),
            "model": model,
            "image_path": str(path),
            "media_type": media_type,
            "prompt": prompt,
        },
    )

    try:
        async with httpx.AsyncClient(
            timeout=30.0,
        ) as client:
            resp = await client.post(
                llm_provider.chat_url(),
                headers=llm_provider.auth_headers(),
                json=payload,
            )
        if resp.status_code >= 400:
            log_trace(
                llm_trace_logger,
                "vision_error",
                {
                    "call_id": call_id,
                    "provider": llm_provider.provider_name(),
                    "model": model,
                    "status_code": resp.status_code,
                    "response_text": resp.text,
                },
            )
            logger.error("Vision API error %s: %s", resp.status_code, resp.text[:300])
            return ""
        data = _normalize_vision_response(resp.json())
        content = data["choices"][0]["message"]["content"]
        log_trace(
            llm_trace_logger,
            "vision_response",
            {
                "call_id": call_id,
                "provider": llm_provider.provider_name(),
                "model": model,
                "status_code": resp.status_code,
                "response": data,
            },
        )
        logger.info("Image description: %s", content[:120])
        return content.strip()
    except Exception as exc:
        log_trace(
            llm_trace_logger,
            "vision_error",
            {
                "call_id": call_id,
                "provider": llm_provider.provider_name(),
                "model": model,
                "error": str(exc),
            },
        )
        logger.error("Vision API call failed: %s", exc)
        return ""


async def image_url_to_text(image_url: str) -> str:
    """Describe a remote image URL using the configured provider's vision model."""
    url = str(image_url or "").strip()
    if not url:
        return ""

    model = llm_provider.vision_model()
    prompt = (
        "用中文回答。请优先转录图中可见文字、游戏界面文字、UI文字和截图文字；"
        "然后用一两句话描述画面主体、人物动作、场景和情绪。不要评价，不要编造。"
    )
    call_id = uuid.uuid4().hex
    image_data = url
    payload = _vision_payload(
        model=model,
        prompt=prompt,
        image_data=image_data,
        max_tokens=500,
    )
    log_trace(
        llm_trace_logger,
        "vision_request",
        {
            "call_id": call_id,
            "provider": llm_provider.provider_name(),
            "model": model,
            "image_url": url,
            "prompt": prompt,
        },
    )

    try:
        async with httpx.AsyncClient(
            timeout=30.0,
        ) as client:
            resp = await client.post(
                llm_provider.chat_url(),
                headers=llm_provider.auth_headers(),
                json=payload,
            )
        if resp.status_code >= 400:
            log_trace(
                llm_trace_logger,
                "vision_error",
                {
                    "call_id": call_id,
                    "provider": llm_provider.provider_name(),
                    "model": model,
                    "status_code": resp.status_code,
                    "response_text": resp.text,
                },
            )
            logger.error(
                "Remote vision API error %s: %s",
                resp.status_code,
                resp.text[:300],
            )
            return ""
        data = _normalize_vision_response(resp.json())
        content = data["choices"][0]["message"]["content"]
        log_trace(
            llm_trace_logger,
            "vision_response",
            {
                "call_id": call_id,
                "provider": llm_provider.provider_name(),
                "model": model,
                "status_code": resp.status_code,
                "response": data,
            },
        )
        logger.info("Remote image description: %s", content[:120])
        return str(content or "").strip()
    except Exception as exc:
        log_trace(
            llm_trace_logger,
            "vision_error",
            {
                "call_id": call_id,
                "provider": llm_provider.provider_name(),
                "model": model,
                "error": str(exc),
            },
        )
        logger.error("Remote vision API call failed: %s", exc)
        return ""


def _vision_payload(
    *,
    model: str,
    prompt: str,
    image_data: str,
    max_tokens: int,
) -> dict:
    if llm_provider.provider_protocol() == llm_provider.PROTOCOL_ANTHROPIC:
        return {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": image_data},
                        },
                    ],
                }
            ],
        }
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data}},
                ],
            }
        ],
        "max_tokens": max_tokens,
    }


def _normalize_vision_response(data: dict) -> dict:
    if llm_provider.provider_protocol() != llm_provider.PROTOCOL_ANTHROPIC:
        return data
    content_blocks = data.get("content") or []
    text_parts = [
        str(block.get("text") or "")
        for block in content_blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    content = "".join(text_parts)
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": data.get("usage"),
    }


def _content_with_image_description(content: str, image_description: str) -> str:
    description = str(image_description or "").strip()
    if not description:
        return content
    return f"[附图中显示：{description}] {content}"


# ---------------------------------------------------------------------------
# Shared observation orchestration + voice shaping
# ---------------------------------------------------------------------------


async def observe_for_adapter(
    runtime: Any,
    persona_name: str,
    content: str,
    *,
    platform: str,
    save_policy: str,
    image_url: str = "",
) -> tuple[ObservationResult, str]:
    """Run one observation turn on behalf of a thin HTTP adapter.

    Sets a request-id trace token, optionally describes the attached image,
    and delegates to ``runtime.observe`` with the adapter's platform and save
    policy. Returns ``(result, image_description)`` — ``image_description`` is
    ``""`` when no image was given or it could not be described.
    """
    trace_token = set_request_id(f"adapter-{uuid.uuid4().hex}")
    try:
        image_description = await image_url_to_text(image_url) if image_url else ""
        observed_content = _content_with_image_description(content, image_description)
        result = await runtime.observe(
            persona_name,
            observed_content,
            save_policy=save_policy,
            source={"platform": platform},
        )
        return result, image_description
    finally:
        reset_request_id(trace_token)


def voices_payload(
    result: ObservationResult,
    *,
    censor: Callable[[str], str],
) -> list[dict[str, Any]]:
    """Flatten an ``ObservationResult`` into the compact voice list.

    Each entry carries ``skill``, ``skill_display_name``, ``dice``, ``passed``,
    and ``voice_line`` (censored via ``censor``). Monologues with an empty
    voice line are skipped.
    """
    voices: list[dict[str, Any]] = []
    for monologue in result.monologues:
        voice_line = (
            monologue.get("voice_line") or monologue.get("content") or ""
        ).strip()
        if not voice_line:
            continue
        skill_name = monologue.get("skill_name", "")
        voices.append(
            {
                "skill": skill_name,
                "skill_display_name": skill_display_name(skill_name),
                "dice": monologue.get("dice_roll", ""),
                "passed": monologue.get("passed", False),
                "voice_line": censor(voice_line),
            }
        )
    return voices


def censor_text(text: str) -> str:
    """Strip banned words for Chinese social-media compliance."""
    # Profanity and politically sensitive terms
    banned = [
        "他妈",
        "你妈",
        "操你",
        "傻逼",
        "牛逼",
        "卧槽",
        "我操",
        "fuck",
        "shit",
        "damn",
        "自杀",
        "去死",
        "杀了他",
        "弄死",
    ]
    result = text
    for word in banned:
        result = result.replace(word, "***")
    return result
