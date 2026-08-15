"""Canonical original voice pack (docs §8/§7.7 clean-room).

All 24 skill voices ship with original system prompts, lore descriptions, and
sample voice lines so the experience holds without the third-party Disco
Elysium corpus. The JSON is packaged with the wheel (pyproject package-data)
and loaded via importlib.resources. The original corpus
(skill_dialogues.json, thought images) is optional and removable via
``scripts/export_original_corpus.py``.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def _pack_path():
    return resources.files("inland_empire.lore.data").joinpath(
        "original_voice_pack.json"
    )


def load_original_voice_pack() -> dict[str, dict[str, Any]]:
    with _pack_path().open(encoding="utf-8") as handle:
        entries = json.load(handle)
    pack: dict[str, dict[str, Any]] = {}
    for entry in entries:
        name = str(entry.get("skill_name") or "").strip()
        if not name:
            raise ValueError("original voice pack entry missing skill_name")
        if name in pack:
            raise ValueError(f"duplicate skill_name in original voice pack: {name}")
        for field in ("archetype", "lore_description", "system_prompt", "voice_lines"):
            if field not in entry:
                raise ValueError(f"original voice pack entry {name!r} missing {field!r}")
        if len(entry["voice_lines"]) < 2:
            raise ValueError(f"original voice pack entry {name!r} needs >=2 voice_lines")
        pack[name] = entry
    if len(pack) != 24:
        raise ValueError(f"original voice pack must contain 24 skills, got {len(pack)}")
    return pack


ORIGINAL_VOICE_PACK = load_original_voice_pack()
