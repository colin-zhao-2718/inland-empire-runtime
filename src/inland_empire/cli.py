"""
Inland Empire — CLI

Usage::

    ie observe "some text"
    ie observe --save "some text"
    ie observe --json < article.txt
    ie status
    ie thoughts
    ie init
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from inland_empire.settings import ENV_PATH, ensure_backend_on_path

ensure_backend_on_path()
load_dotenv(ENV_PATH)

from inland_empire.agent import ObservationResult  # noqa: E402
from inland_empire.core.psyche_model import BaseAttributes  # noqa: E402
from inland_empire.demo.reference_demo import run_reference_demo  # noqa: E402
from inland_empire.llm.providers import chat as llm_provider  # noqa: E402
from inland_empire.managers.agent_manager import (  # noqa: E402
    SessionNotFoundError,
    agent_manager,
)
from inland_empire.observability.logging_config import setup_logging  # noqa: E402
from inland_empire.observability.trace_logging import (  # noqa: E402
    llm_trace_logger,
    log_trace,
    reset_request_id,
    set_request_id,
)
from inland_empire.observability.turn_trace import format_turn_trace  # noqa: E402
from inland_empire.persistence import runtime_store as database  # noqa: E402
from inland_empire.runtime.agent_runtime import AgentRuntime  # noqa: E402
from inland_empire.utils.formatters import skill_display_name  # noqa: E402

logger = logging.getLogger("InlandEmpire.CLI")


# ---------------------------------------------------------------------------
# Vision helper — describes images before cognitive pipeline
# ---------------------------------------------------------------------------


async def image_to_text(image_path: str) -> str:
    """Describe an image using the configured provider's vision model.

    Returns a short Chinese description suitable as context for the
    cognitive pipeline, or an empty string on failure.
    """
    import base64

    import httpx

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
        raw_b64=b64_data,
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

    import httpx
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
        raw_b64="",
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
    raw_b64: str,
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
        "choices": [
            {
                "message": {"role": "assistant", "content": content}
            }
        ],
        "usage": data.get("usage"),
    }


def _content_with_image_description(content: str, image_description: str) -> str:
    description = str(image_description or "").strip()
    if not description:
        return content
    return f"[附图中显示：{description}] {content}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_result(
    result: ObservationResult,
    *,
    json_output: bool = False,
    raw: bool = False,
    show_trace: bool = False,
) -> None:
    """Pretty-print or JSON-dump an ObservationResult."""
    if json_output:
        payload = {
            "content": result.content,
            "safety": result.safety,
            "thought_activation": result.thought_activation,
            "thought_research_resonance_event": result.thought_research_resonance_event,
            "internalization_events": result.internalization_events,
            "response_mode": result.response_mode,
            "needs_background": result.needs_background,
            "background_context": result.background_context,
            "active_skills": result.active_skills,
            "resonated_skill": result.resonated_skill,
            "monologues": result.monologues,
            "response": result.response,
            "detected_entities": result.detected_entities,
            "evolution_thought_id": result.evolution_thought_id,
            "compose_plan": result.compose_plan,
            "turn_trace": result.turn_trace,
            "effects": [
                {
                    "kind": effect.kind,
                    "phase": effect.phase,
                    "depends_on": list(effect.depends_on),
                    "idempotency_key": effect.idempotency_key,
                }
                for effect in result.effects
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    # -- pretty print -------------------------------------------------------
    if result.safety.get("triggered"):
        print(f"\n⚠️  SAFETY: {result.safety.get('severity', 'unknown').upper()}")
        print(f"   {result.response}")
    elif raw:
        _print_raw(result)
    else:
        _print_full(result)

    if show_trace:
        print(format_turn_trace(result.turn_trace))
        print()


def _censor(text: str) -> str:
    """Strip banned words for Chinese social-media compliance."""
    # Profanity and politically sensitive terms
    banned = [
        "他妈", "你妈", "操你", "傻逼", "牛逼", "卧槽", "我操",
        "fuck", "shit", "damn",
        "自杀", "去死", "杀了他", "弄死",
    ]
    result = text
    for word in banned:
        result = result.replace(word, "***")
    return result


def _print_raw(result: ObservationResult) -> None:
    """Print skill voices ready to copy-paste as social media comments."""
    # Sort: passed first, then by confidence — but keep failures visible
    voices = sorted(
        result.monologues,
        key=lambda m: (not m.get("passed", False), -(m.get("confidence", 0) or 0)),
    )
    for monologue in voices:
        voice_line = monologue.get("voice_line", "").strip()
        if not voice_line:
            continue
        voice_line = _censor(voice_line)
        skill = monologue.get("skill_name", "Unknown")
        dice = monologue.get("dice_roll", "")
        passed = monologue.get("passed", False)
        mark = "✓" if passed else "✗"
        print(f"[{dice}] {mark} {skill}: {voice_line}")
    if not voices:
        print("（你的大脑中一片寂静。）")


def _print_full(result: ObservationResult) -> None:
    """Print full monologues with dice, synthesis, and thought events."""
    print()
    for monologue in result.monologues:
        skill = monologue.get("skill_name", "Unknown")
        attr = monologue.get("attribute", "???")
        dice = monologue.get("dice_roll", "")
        passed = monologue.get("passed", False)
        content = monologue.get("content", "")

        status_mark = "✓" if passed else "✗"
        print(f"  [{skill} ({attr}) {dice}] {status_mark}")
        print(f"    {content}")
        print()

    if result.response:
        print("━━━ Synthesis ━━━")
        print(result.response)
        print()

    if result.evolution_thought_id:
        print(f"  💡 Thought evolved: {result.evolution_thought_id}")

    if result.thought_activation:
        ta = result.thought_activation
        print(f"  🌊 Thought activated: {ta.get('name', '?')} (score={ta.get('score', 0):.3f})")

    if result.thought_research_resonance_event:
        rre = result.thought_research_resonance_event
        print(f"  🔬 Thought resonating: {rre.get('name', '?')} "
              f"({rre.get('progress_before', 0)}/{rre.get('required_progress', 0)})")

    for event in result.internalization_events:
        print(f"  🧠 Thought settled: {event.get('thought_name', '?')}")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

async def cmd_observe(args: argparse.Namespace) -> None:
    setup_logging(os.getenv("IE_LOG_DIR", "data/logs"))
    trace_token = set_request_id(f"cli-{uuid.uuid4().hex}")
    try:
        await _cmd_observe_inner(args)
    finally:
        reset_request_id(trace_token)


async def _cmd_observe_inner(args: argparse.Namespace) -> None:
    content = args.content
    if not content and not sys.stdin.isatty():
        content = sys.stdin.read().strip()
    if not content:
        print("Error: no content provided. Use 'ie observe \"text\"' or pipe content.", file=sys.stderr)
        sys.exit(1)

    # -- describe attached image before cognitive pipeline ---------------
    if args.image:
        img_desc = await image_to_text(args.image)
        if img_desc:
            content = f"[附图中显示：{img_desc}] {content}"
            if not args.json:
                print(f"[📷 图片描述]: {img_desc}\n")

    persona_name = os.getenv("IE_PERSONA_ID", "cli-default")

    source = None
    if getattr(args, "source", None):
        source = {"platform": args.source, "author": getattr(args, "author", None)}

    # All context hydration, full save, event surfacing/acknowledgment, and
    # cache invalidation live in AgentRuntime (docs/product_direction.md §7.3).
    runtime = AgentRuntime()
    try:
        result = await runtime.observe(
            persona_name,
            content,
            save_policy="save" if args.save else "ephemeral",
            source=source,
        )
    except SessionNotFoundError:
        print(
            f"Error: persona '{persona_name}' not found. Run 'ie init' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    _print_result(result, json_output=args.json, raw=args.raw, show_trace=args.trace)


# ---------------------------------------------------------------------------
# ie serve — local HTTP endpoint for browser extension
# ---------------------------------------------------------------------------

SERVER_PORT = int(os.getenv("IE_SERVE_PORT", "8765"))


def cmd_serve(args: argparse.Namespace) -> None:
    """Start a local HTTP server for the Chrome extension to call."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    log_path = setup_logging(os.getenv("IE_LOG_DIR", "data/logs"))
    persona_name = os.getenv("IE_PERSONA_ID", "cli-default")
    runtime = AgentRuntime()

    async def observe_extension_request(
        content: str,
        image_url: str,
        platform: str,
    ) -> tuple[ObservationResult, str]:
        trace_token = set_request_id(f"serve-{uuid.uuid4().hex}")
        try:
            image_description = await image_url_to_text(image_url) if image_url else ""
            observed_content = _content_with_image_description(content, image_description)
            # ephemeral: the extension is display-only — no writes, no event
            # consumption; context is still hydrated (reads are always allowed)
            result = await runtime.observe(
                persona_name,
                observed_content,
                save_policy="ephemeral",
                source={"platform": platform},
            )
            return result, image_description
        finally:
            reset_request_id(trace_token)

    class ObserveHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/observe":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            content = body.get("content", "")
            image_urls = body.get("image_urls") or []
            image_url = body.get("image_url", "")
            if not image_url and isinstance(image_urls, list) and image_urls:
                image_url = str(image_urls[0] or "")

            platform = body.get("platform", "xiaoheihe")
            result, image_description = asyncio.run(
                observe_extension_request(content, image_url, platform)
            )

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            voices = []
            for monologue in result.monologues:
                voice_line = (
                    monologue.get("voice_line")
                    or monologue.get("content")
                    or ""
                ).strip()
                if not voice_line:
                    continue
                voices.append(
                    {
                        "skill": monologue.get("skill_name", ""),
                        "skill_display_name": skill_display_name(
                            monologue.get("skill_name", "")
                        ),
                        "dice": monologue.get("dice_roll", ""),
                        "passed": monologue.get("passed", False),
                        "voice_line": _censor(voice_line),
                    }
                )
            self.wfile.write(
                json.dumps(
                    {
                        "voices": voices,
                        "image_description": _censor(image_description),
                    },
                    ensure_ascii=False,
                ).encode()
            )

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def log_message(self, fmt, *args):
            logger.info("serve: %s", fmt % args)

    server = HTTPServer(("127.0.0.1", SERVER_PORT), ObserveHandler)
    print(f"🦞 Inland Empire serving on http://127.0.0.1:{SERVER_PORT}/observe")
    print(f"   Persona: {os.getenv('IE_PERSONA_ID', 'cli-default')}")
    print(f"   Logs: {log_path}")
    print("   Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


# ---------------------------------------------------------------------------
# ie gui — local interactive reference experience
# ---------------------------------------------------------------------------


def cmd_gui(args: argparse.Namespace) -> None:
    """Start the local interactive GUI (docs/product_direction.md §3)."""
    import webbrowser

    from inland_empire.gui.server import GUI_DEFAULT_PORT, make_gui_server

    setup_logging(os.getenv("IE_LOG_DIR", "data/logs"))
    port = int(os.getenv("IE_GUI_PORT", GUI_DEFAULT_PORT))
    server = make_gui_server(port)
    url = f"http://127.0.0.1:{port}/"
    print("🦞 Inland Empire GUI")
    print(f"   {url}")
    print(f"   默认人格: {os.getenv('IE_PERSONA_ID', 'cli-default')}（可在侧栏切换）")
    print("   按 Ctrl+C 停止。")
    try:
        webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


async def cmd_status(args: argparse.Namespace) -> None:
    persona_name = os.getenv("IE_PERSONA_ID", "cli-default")
    try:
        agent = agent_manager.get_session(persona_name)
    except SessionNotFoundError:
        print(f"No persona found for '{persona_name}'. Run 'ie init' first.")
        return

    psyche = agent.user_psyche
    attrs = psyche.base_attributes
    print(f"Persona: {persona_name}  (id: {agent.persona_id})")
    print("Attributes:")
    print(f"  Intellect:  {attrs.intellect}")
    print(f"  Psyche:     {attrs.psyche}")
    print(f"  Physique:   {attrs.physique}")
    print(f"  Motorics:   {attrs.motorics}")
    print(f"Thoughts: {len(psyche.thoughts)}")
    for t in psyche.thoughts:
        state = t.state.value if hasattr(t.state, "value") else str(t.state)
        print(f"  [{state.upper()}] {t.name} ({t.progress}/{t.required_progress})")
    print(f"Memory vectors: {agent.memory_store.count()}")


async def cmd_thoughts(args: argparse.Namespace) -> None:
    persona_id = os.getenv("IE_PERSONA_ID", "cli-default")
    try:
        agent = agent_manager.get_session(persona_id)
    except SessionNotFoundError:
        print(f"No persona found for '{persona_id}'. Run 'ie init' first.")
        return

    for t in agent.user_psyche.thoughts:
        state = t.state.value if hasattr(t.state, "value") else str(t.state)
        mods = t.resolution_modifiers if state == "internalized" else t.research_modifiers
        mod_str = ", ".join(f"{k}:{v:+d}" for k, v in (mods or {}).items()) if mods else ""
        print(f"[{state.upper()}] {t.name}")
        print(f"  Progress: {t.progress}/{t.required_progress}")
        if mod_str:
            print(f"  Modifiers: {mod_str}")
        if t.problem:
            print(f"  Problem: {t.problem[:120]}...")
        print()


async def cmd_init(args: argparse.Namespace) -> None:
    persona_name = os.getenv("IE_PERSONA_ID", "cli-default")

    # Check if user already exists by username.
    existing_user = database.get_user_by_username(persona_name)
    if existing_user is not None:
        # Normalise: sqlite3.Row | dict → get the id
        user_id = existing_user["id"] if isinstance(existing_user, dict) else existing_user["id"]
        print(f"Persona '{persona_name}' already exists (id={user_id}).")
        print(f"  Set IE_PERSONA_ID={user_id} and use 'ie status' to inspect.")
        print("  To reset: delete the database and re-run 'ie init'.")
        return

    # Attribute selection: custom if any flag is set.
    any_attr_set = any(
        getattr(args, attr, None) is not None
        for attr in ("intellect", "psyche", "physique", "motorics")
    )
    if any_attr_set:
        attrs = BaseAttributes(
            intellect=args.intellect if args.intellect is not None else 3,
            psyche=args.psyche if args.psyche is not None else 3,
            physique=args.physique if args.physique is not None else 3,
            motorics=args.motorics if args.motorics is not None else 3,
        )
    else:
        print("Creating new persona. Default attributes: 3/3/3/3")
        print("Use --intellect/--psyche/--physique/--motorics to customize.")
        attrs = BaseAttributes()

    # Create user through runtime_store (routes to active backend).
    import hashlib
    import secrets

    salt = secrets.token_bytes(16)
    password_hash = (
        "pbkdf2_sha256$100000$"
        f"{salt.hex()}$"
        f"{hashlib.pbkdf2_hmac('sha256', b'cli', salt, 100000).hex()}"
    )
    try:
        user_id = database.create_user(persona_name, password_hash)
    except Exception as exc:
        print(f"Error creating persona: {exc}", file=sys.stderr)
        sys.exit(1)

    # Set attributes on the profile (via runtime_store).
    database.update_user_profile(user_id, attrs.model_dump(), has_onboarded=True)

    # Ensure game-seeded definitions exist (idempotent)
    try:
        from inland_empire.logic.thought_reference_seed import (
            build_game_seed_records,
            load_seed_thoughts,
            sync_game_seed_definitions,
        )
        from inland_empire.settings import SOURCE_DATA_DIR, THOUGHTS_ENRICHED_JSON

        thoughts_data = load_seed_thoughts(THOUGHTS_ENRICHED_JSON)
        records = build_game_seed_records(thoughts_data, image_dir=SOURCE_DATA_DIR / "images")
        synced = sync_game_seed_definitions(records)
        logger.info("Ensured %s game-seeded thought definitions exist", synced)
    except Exception as exc:
        logger.warning("Could not seed thought definitions: %s", exc)

    # Warm the session cache under the UUID.
    agent_manager.clear_session(user_id)
    agent = agent_manager.get_session(user_id)

    print(f"Persona '{persona_name}' initialized.")
    print(f"  Persona ID:  {user_id}")
    print(f"  Attributes:  I:{attrs.intellect} P:{attrs.psyche} PH:{attrs.physique} M:{attrs.motorics}")
    print(f"  Thoughts:    {len(agent.user_psyche.thoughts)}")
    print()
    print(f"  To use this persona, set:  export IE_PERSONA_ID={user_id}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ie",
        description="Inland Empire — Disco Elysium cognitive agent",
    )
    sub = parser.add_subparsers(dest="command")

    # -- observe ------------------------------------------------------------
    obs = sub.add_parser("observe", help="Run the cognitive pipeline on text")
    obs.add_argument("content", nargs="?", help="Text to process")
    obs.add_argument("--save", action="store_true", help="Persist to storage")
    obs.add_argument("--json", action="store_true", help="Output as JSON")
    obs.add_argument("--trace", action="store_true", help="Show a readable agent execution trace")
    obs.add_argument("--raw", action="store_true", help="Comment mode: skill voice lines only, no synthesis, no dice")
    obs.add_argument("--image", help="Path to an image to describe before processing")
    obs.add_argument("--source", help="Source platform (twitter, reddit, etc.)")
    obs.add_argument("--author", help="Source author handle")

    # -- demo (offline reference experience) --------------------------------
    sub.add_parser("demo", help="Run the offline demo persona reference experience")

    # -- serve (Chrome extension endpoint) ---------------------------------
    sub.add_parser("serve", help="Start local HTTP server for browser extension")

    # -- gui (local interactive reference experience) ----------------------
    sub.add_parser("gui", help="Start the local interactive GUI (opens browser)")

    # -- status -------------------------------------------------------------
    sub.add_parser("status", help="Show persona attributes and thoughts")

    # -- thoughts -----------------------------------------------------------
    sub.add_parser("thoughts", help="List thought cabinet")

    # -- init ---------------------------------------------------------------
    init_p = sub.add_parser("init", help="Initialize a new persona")
    init_p.add_argument("--intellect", type=int, choices=range(1, 7), help="Intellect attribute (1-6)")
    init_p.add_argument("--psyche", type=int, choices=range(1, 7), help="Psyche attribute (1-6)")
    init_p.add_argument("--physique", type=int, choices=range(1, 7), help="Physique attribute (1-6)")
    init_p.add_argument("--motorics", type=int, choices=range(1, 7), help="Motorics attribute (1-6)")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Ensure the database schema exists before any command queries it.
    database.init_db()

    if args.command == "observe":
        asyncio.run(cmd_observe(args))
    elif args.command == "demo":
        sys.exit(run_reference_demo())
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "gui":
        cmd_gui(args)
    elif args.command == "status":
        asyncio.run(cmd_status(args))
    elif args.command == "thoughts":
        asyncio.run(cmd_thoughts(args))
    elif args.command == "init":
        asyncio.run(cmd_init(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
