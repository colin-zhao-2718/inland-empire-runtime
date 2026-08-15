"""Clean-room original voice pack tests (docs §8 / engine work §7.7)."""

import json
from importlib import resources
from pathlib import Path

import pytest

from inland_empire.lore.original_voice_pack import ORIGINAL_VOICE_PACK
from inland_empire.persona.skills_library import SKILLS
from inland_empire.prompts.cognition import (
    build_failed_freeform_skill_prompt,
    build_freeform_persona_prompt,
    build_grounded_skill_system_prompt,
)
from inland_empire.prompts.narrative import (
    build_freeform_synthesis_prompt,
    build_grounded_rewrite_prompt,
    build_grounded_synthesis_prompt,
)
from inland_empire.prompts.onboarding import ONBOARDING_SYSTEM_PROMPT
from inland_empire.prompts.skills import SKILL_SYSTEM_PROMPTS
from inland_empire.prompts.thoughts import THOUGHT_ENRICHMENT_PROMPT

BANNED_GAME_TERMS = [
    "瑞瓦肖",
    "马丁内斯",
    "简卡普",
    "迪德里达达",
    "41分局",
    "极乐迪斯科",
    "Disco Elysium",
    "ZA/UM",
]

PACK_PATH = resources.files("inland_empire.lore.data").joinpath(
    "original_voice_pack.json"
)


def test_original_voice_pack_has_24_complete_entries():
    entries = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    assert len(entries) == 24
    assert len({entry["skill_name"] for entry in entries}) == 24
    for entry in entries:
        assert set(entry) == {
            "skill_name",
            "archetype",
            "lore_description",
            "system_prompt",
            "voice_lines",
        }
        assert len(entry["voice_lines"]) >= 2


def test_original_voice_pack_has_no_game_proper_nouns():
    text = PACK_PATH.read_text(encoding="utf-8")
    for term in BANNED_GAME_TERMS:
        assert term not in text, term


def test_loader_and_prompts_are_sourced_from_pack():
    assert len(ORIGINAL_VOICE_PACK) == 24
    assert len(SKILL_SYSTEM_PROMPTS) == 24
    for name, entry in ORIGINAL_VOICE_PACK.items():
        assert SKILL_SYSTEM_PROMPTS[name] == entry["system_prompt"]
        assert "瑞瓦肖" not in entry["system_prompt"]
        assert "马丁内斯" not in entry["system_prompt"]


def test_skills_library_lore_matches_pack():
    assert len(SKILLS) == 24
    for skill in SKILLS:
        assert skill.lore_description == ORIGINAL_VOICE_PACK[skill.name][
            "lore_description"
        ]


def test_runtime_prompt_builders_have_no_game_proper_nouns():
    prompts = [
        build_freeform_synthesis_prompt("[Logic]: x", "- none"),
        build_grounded_synthesis_prompt(
            background_summary="bg",
            risk_level="low",
            factual_claims="- f",
            uncertainties="- u",
            compose_plan={},
            anchor_block="[none]",
            chorus_block="[none]",
            memory_context_block="- none",
        ),
        build_grounded_rewrite_prompt(
            compose_plan={},
            background_summary="bg",
            memory_context_block="- none",
            draft="draft",
        ),
        build_freeform_persona_prompt(
            original_lore="",
            skill_system_prompt="你是 Logic。",
            memory_context_block="- none",
        ),
        build_failed_freeform_skill_prompt("Logic", "你是 Logic。", "- none", ""),
        build_grounded_skill_system_prompt(
            skill_name="Logic",
            role="anchor",
            role_prompt="role",
            background_summary="bg",
            risk_level="low",
            facts_block="- f",
            uncertainty_block="- u",
            memory_context_block="- none",
        ),
        ONBOARDING_SYSTEM_PROMPT,
        THOUGHT_ENRICHMENT_PROMPT,
    ]
    for prompt in prompts:
        for term in BANNED_GAME_TERMS:
            assert term not in prompt, (term, prompt[:80])


def test_export_original_corpus_moves_and_is_idempotent(tmp_path, monkeypatch):
    import scripts.export_original_corpus as exporter

    source = tmp_path / "source_data"
    original = tmp_path / "original"
    source.mkdir()
    (source / "skill_dialogues.json").write_text("[]", encoding="utf-8")
    (source / "images").mkdir()
    (source / "images" / "thought.png").write_bytes(b"x")

    monkeypatch.setattr(exporter, "SOURCE_DATA_DIR", source)
    monkeypatch.setattr(exporter, "ORIGINAL_DIR", original)
    monkeypatch.setattr(exporter, "CHROMA_PATH", tmp_path / "chroma")

    assert exporter.main() == 0
    assert not (source / "skill_dialogues.json").exists()
    assert not (source / "images").exists()
    assert (original / "skill_dialogues.json").exists()
    assert (original / "images" / "thought.png").exists()

    # idempotent second run
    assert exporter.main() == 0


def test_export_purges_derived_chroma_lore_collection(tmp_path, monkeypatch):
    import chromadb

    import scripts.export_original_corpus as exporter

    chroma_dir = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    client.create_collection("skill_dialogues").add(
        ids=["d1"], documents=["third-party dialogue"]
    )

    source = tmp_path / "source_data"
    original = tmp_path / "original"
    source.mkdir()
    (source / "skill_dialogues.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(exporter, "SOURCE_DATA_DIR", source)
    monkeypatch.setattr(exporter, "ORIGINAL_DIR", original)
    monkeypatch.setattr(exporter, "CHROMA_PATH", chroma_dir)

    assert exporter.main() == 0

    client2 = chromadb.PersistentClient(path=str(chroma_dir))
    collections = client2.list_collections()
    assert "skill_dialogues" not in {c.name for c in collections}


def test_wheel_packages_voice_pack_json(tmp_path):
    import subprocess
    import sys
    import zipfile

    try:
        import setuptools.build_meta  # noqa: F401
    except ImportError:
        pytest.skip("setuptools.build_meta unavailable; cannot build a wheel")

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(tmp_path),
            str(root),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
    assert any(
        name.endswith("inland_empire/lore/data/original_voice_pack.json")
        for name in names
    )


def test_export_aborts_when_lore_cache_purge_fails(tmp_path, monkeypatch):
    import scripts.export_original_corpus as exporter

    source = tmp_path / "source_data"
    source.mkdir()
    (source / "skill_dialogues.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(exporter, "SOURCE_DATA_DIR", source)
    monkeypatch.setattr(exporter, "ORIGINAL_DIR", tmp_path / "original")

    def _boom(_path):
        raise RuntimeError("chroma store locked")

    monkeypatch.setattr(exporter, "_purge_skill_dialogues_collection", _boom)

    assert exporter.main() == 1
    # abort happens before any file is moved: no silent partial export
    assert (source / "skill_dialogues.json").exists()
    assert not (tmp_path / "original" / "skill_dialogues.json").exists()


def test_export_aborts_when_chromadb_missing_but_cache_dir_exists(tmp_path, monkeypatch):
    import sys

    import scripts.export_original_corpus as exporter

    source = tmp_path / "source_data"
    source.mkdir()
    (source / "skill_dialogues.json").write_text("[]", encoding="utf-8")
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir()
    monkeypatch.setattr(exporter, "SOURCE_DATA_DIR", source)
    monkeypatch.setattr(exporter, "ORIGINAL_DIR", tmp_path / "original")
    monkeypatch.setattr(exporter, "CHROMA_PATH", chroma_dir)
    monkeypatch.setitem(sys.modules, "chromadb", None)

    assert exporter.main() == 1
    assert (source / "skill_dialogues.json").exists()
    assert not (tmp_path / "original" / "skill_dialogues.json").exists()


def test_export_aborts_on_destination_collision(tmp_path, monkeypatch):
    import scripts.export_original_corpus as exporter

    source = tmp_path / "source_data"
    original = tmp_path / "original"
    source.mkdir()
    original.mkdir()
    (source / "skill_dialogues.json").write_text("[]", encoding="utf-8")
    (original / "skill_dialogues.json").write_text("stale", encoding="utf-8")

    monkeypatch.setattr(exporter, "SOURCE_DATA_DIR", source)
    monkeypatch.setattr(exporter, "ORIGINAL_DIR", original)
    monkeypatch.setattr(exporter, "CHROMA_PATH", tmp_path / "chroma")

    assert exporter.main() == 1
    assert (source / "skill_dialogues.json").exists()
    assert (original / "skill_dialogues.json").read_text(encoding="utf-8") == "stale"
