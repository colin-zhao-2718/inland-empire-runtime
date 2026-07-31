import hashlib
import json
import re


def legacy_english_slug(english_name: str) -> str:
    s = (english_name or "").lower().strip()
    s = s.replace(" ", "_").replace("'", "").replace("(", "").replace(")", "")
    return s


def stable_thought_id(name: str, english_name: str = "") -> str:
    seed = (english_name or name or "").strip().lower()
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
    return f"thought_{digest}"


def normalize_trigger_semantics(raw: object) -> list[str]:
    if raw is None:
        return []

    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []

        if text.startswith("[") and text.endswith("]"):
            try:
                arr = json.loads(text)
                if isinstance(arr, list):
                    return [str(x).strip() for x in arr if str(x).strip()]
            except Exception:
                pass

        parts = re.split(r"[，,、;；\s]+", text)
        return [p.strip() for p in parts if p.strip()]

    return [str(raw).strip()] if str(raw).strip() else []


def thought_embedding_text(name: str, trigger_semantics: object) -> str:
    triggers = normalize_trigger_semantics(trigger_semantics)
    if triggers:
        return f"{name}\n" + "\n".join(triggers)
    return name


SEMANTIC_TEXT_VERSION = "v1"


def build_thought_semantic_text(
    name: str, problem: str = "", trigger_semantics: object = None
) -> str:
    parts = [name.strip()]
    if problem and str(problem).strip():
        parts.append(str(problem).strip())

    triggers = normalize_trigger_semantics(trigger_semantics)
    parts.extend(triggers)
    return "\n".join(part for part in parts if part)


def thought_image_filename(english_name: str) -> str:
    slug = legacy_english_slug(english_name)
    return f"thought_{slug}.png" if slug else ""
