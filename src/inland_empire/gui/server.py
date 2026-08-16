"""
Local GUI adapter — a thin layer over AgentRuntime.

The reference experience (docs/product_direction.md §3): one command serves a
single static page and three JSON endpoints, all over the existing runtime
seam. No web framework, no frontend build — stdlib server + one HTML file.

Endpoints:
    GET  /          static GUI page
    GET  /images/*  thought artwork (served from IMAGES_DIR, traversal-safe)
    GET  /status    persona state (thought cabinet, skill stats)
    POST /observe   one journal turn through AgentRuntime.observe()
    POST /demo      seed the ownership-guarded demo persona
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from inland_empire import config
from inland_empire.agent import ObservationResult
from inland_empire.core.output_contract import (
    GUI_VOICE_LIMIT,
    select_primary_voices,
)
from inland_empire.managers.agent_manager import SessionNotFoundError
from inland_empire.persistence import runtime_store as database
from inland_empire.persona.skills_library import SKILLS, get_skill_definition
from inland_empire.runtime.agent_runtime import AgentRuntime
from inland_empire.settings import IMAGES_DIR
from inland_empire.utils.formatters import skill_display_name

logger = logging.getLogger(__name__)

GUI_DEFAULT_PORT = 8766
DEFAULT_PERSONA = "cli-default"


def resolve_persona(requested: str) -> str:
    return (requested or config.persona_id()).strip()


def _load_index_html() -> bytes:
    return resources.files("inland_empire.gui").joinpath("index.html").read_bytes()


def build_observe_payload(result: ObservationResult) -> dict[str, Any]:
    """Flatten an ObservationResult into the stable GUI render contract.

    The backend owns the display roster (at most 1 primary + 2 auxiliary
    voices). Extra voices are returned as summaries, never truncated here.
    """
    primary_voices, extra_voices = select_primary_voices(
        result.monologues, limit=GUI_VOICE_LIMIT
    )
    monologues: list[dict[str, Any]] = []
    for monologue in primary_voices:
        voice_line = (
            monologue.get("voice_line") or monologue.get("content") or ""
        ).strip()
        if not voice_line:
            continue
        skill_name = monologue.get("skill_name") or ""
        skill_definition = get_skill_definition(skill_name)
        attribute = (
            skill_definition.attribute.value
            if skill_definition is not None
            else monologue.get("attribute") or ""
        )
        monologues.append(
            {
                "skill_name": skill_name,
                "skill_display_name": skill_display_name(skill_name),
                "attribute": attribute,
                "dice_roll": monologue.get("dice_roll") or "",
                "passed": bool(monologue.get("passed")),
                "voice_line": voice_line,
                "role": monologue.get("role") or "",
                "relation": monologue.get("relation") or "supports",
                "priority": int(monologue.get("priority") or 0),
                "intent": monologue.get("intent") or "",
                "is_primary": (
                    bool(monologue.get("is_primary"))
                    if "is_primary" in monologue
                    else (
                        monologue.get("role") == "anchor"
                        or int(monologue.get("priority") or 0) == 1
                    )
                ),
            }
        )

    voice_summaries: list[dict[str, Any]] = []
    for summary in extra_voices:
        summary["skill_display_name"] = skill_display_name(
            summary.get("skill_name") or ""
        )
        voice_summaries.append(summary)

    return {
        "ok": True,
        "response": result.response,
        "response_mode": result.response_mode,
        "safety_triggered": bool(result.safety.get("triggered")),
        "monologues": monologues,
        "voice_summaries": voice_summaries,
        "thought_activation": result.thought_activation,
        "thought_research_resonance_event": result.thought_research_resonance_event,
        "internalization_events": result.internalization_events,
        "psyche_snapshot": result.user_psyche_snapshot,
    }


def resolve_image_path(url_path: str) -> Path | None:
    """Resolve an /images/<filename> request inside IMAGES_DIR.

    Rejects anything that is not a plain filename (no separators, no
    traversal, must resolve to a real file inside IMAGES_DIR).
    """
    filename = url_path.removeprefix("/images/")
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename != Path(filename).name
    ):
        return None
    try:
        candidate = (IMAGES_DIR / filename).resolve()
    except OSError:
        return None
    if not candidate.is_relative_to(IMAGES_DIR.resolve()) or not candidate.is_file():
        return None
    return candidate


def build_status_payload(persona: str) -> dict[str, Any]:
    """Persona state for the sidebar: thought cabinet + skill stats.

    Reads storage directly (no session build) so polling is cheap.
    """
    user_row = database.get_user_by_username(persona)
    user_id = user_row["id"] if user_row is not None else persona
    profile = database.get_user_profile(user_id)
    if profile is None:
        return {"ok": True, "exists": False, "persona": persona}

    thoughts = [
        {
            "name": thought.name,
            "english_name": thought.english_name,
            "state": (
                thought.state.value
                if hasattr(thought.state, "value")
                else str(thought.state)
            ),
            "progress": thought.progress,
            "required_progress": thought.required_progress,
            "problem": thought.problem,
            "resolution": thought.resolution,
            "image_url": thought.image_url or "",
        }
        for thought in profile.thoughts
    ]
    stats = database.list_user_skill_stats(user_id)
    for skill_name, stat in stats.items():
        skill_definition = get_skill_definition(skill_name)
        stat["attribute"] = (
            skill_definition.attribute.value if skill_definition is not None else ""
        )
    skills = [
        {
            "name": skill.name,
            "display_name": skill_display_name(skill.name),
            "attribute": skill.attribute.value,
            "description": skill.description,
            "lore_description": skill.lore_description,
            "activated_count": int(stats.get(skill.name, {}).get("activated_count", 0)),
            "resonated_count": int(stats.get(skill.name, {}).get("resonated_count", 0)),
        }
        for skill in SKILLS
    ]
    return {
        "ok": True,
        "exists": True,
        "persona": persona,
        "persona_id": user_id,
        "attributes": profile.base_attributes.model_dump(),
        "thoughts": thoughts,
        "skill_stats": stats,
        "skills": skills,
    }


class GuiHandler(BaseHTTPRequestHandler):
    runtime: AgentRuntime | None = None
    index_html: bytes = b""

    # -- helpers ----------------------------------------------------------

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, content_type: str) -> None:
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_image(self, path: Path) -> None:
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # -- HTTP -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            self._send_text(self.index_html.decode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path.startswith("/images/"):
            image_path = resolve_image_path(self.path)
            if image_path is None:
                self._send_json({"ok": False, "error": "not found"}, 404)
                return
            self._send_image(image_path)
            return
        if self.path.startswith("/status"):
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(self.path).query)
            persona = resolve_persona((query.get("persona") or [""])[0])
            try:
                self._send_json(build_status_payload(persona))
            except Exception:
                logger.exception("status failed for persona=%s", persona)
                self._send_json({"ok": False, "error": "status failed"}, 500)
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/observe":
            self._handle_observe()
            return
        if self.path == "/demo":
            self._handle_demo()
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    # -- endpoints --------------------------------------------------------

    def _handle_observe(self) -> None:
        assert self.runtime is not None
        body = self._body()
        content = str(body.get("content") or "").strip()
        if not content:
            self._send_json({"ok": False, "error": "content 为空"}, 400)
            return
        persona = resolve_persona(str(body.get("persona") or ""))
        save = bool(body.get("save", True))
        response_language = "en" if body.get("language") == "en" else "zh"
        try:
            result = asyncio.run(
                self.runtime.observe(
                    persona,
                    content,
                    save_policy="save" if save else "ephemeral",
                    source={
                        "platform": "gui",
                        "response_language": response_language,
                    },
                )
            )
        except SessionNotFoundError:
            self._send_json(
                {
                    "ok": False,
                    "error": (
                        f"人格 '{persona}' 不存在：先运行 ie init，"
                        "或在侧栏点击「使用演示人格」。"
                    ),
                },
                404,
            )
            return
        except Exception as exc:
            logger.exception("observe failed for persona=%s", persona)
            self._send_json({"ok": False, "error": str(exc)}, 500)
            return
        self._send_json(build_observe_payload(result))

    def _handle_demo(self) -> None:
        from inland_empire.demo.demo_persona import (
            DemoPersonaOwnershipError,
            ensure_demo_persona,
        )

        try:
            ensure_demo_persona()
        except DemoPersonaOwnershipError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 409)
            return
        except Exception as exc:
            logger.exception("demo persona seeding failed")
            self._send_json({"ok": False, "error": str(exc)}, 500)
            return
        self._send_json({"ok": True, "persona": "demo"})

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        logger.info("gui: %s", fmt % args)


def make_gui_server(port: int | None = None) -> ThreadingHTTPServer:
    config.validate_all()
    port = int(port or config.gui_port())
    GuiHandler.runtime = AgentRuntime()
    GuiHandler.index_html = _load_index_html()
    return ThreadingHTTPServer(("127.0.0.1", port), GuiHandler)
