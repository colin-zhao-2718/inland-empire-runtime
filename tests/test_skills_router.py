"""Tests for the canonical background → preferred-skill mapping.

`logic/skills_router.py` is the single owner of this mapping; the cognition
node and the response-mode analysis consume it (one home per fact).
"""

from inland_empire.logic.skills_router import (
    DEFAULT_POLYPHONY,
    background_anchor_skills,
    background_chorus_skills,
)


def test_anchor_mapping_branches():
    assert background_anchor_skills(["weather"]) == ["Encyclopedia", "Shivers"]
    assert background_anchor_skills(["travel", "risk"]) == ["Encyclopedia", "Logic"]
    assert background_anchor_skills(["history"]) == ["Encyclopedia"]
    assert background_anchor_skills([]) == ["Encyclopedia"]


def test_chorus_mapping_branches():
    assert background_chorus_skills(["risk"]) == [
        "Half Light",
        "Inland Empire",
        "Endurance",
        "Volition",
    ]
    assert background_chorus_skills(["environment"]) == ["Inland Empire", "Composure"]
    assert background_chorus_skills(["history"]) == ["Conceptualization", "Rhetoric"]
    assert background_chorus_skills([]) == ["Volition", "Inland Empire"]


def test_default_polyphony_constant():
    assert DEFAULT_POLYPHONY == ["Logic", "Volition", "Inland Empire"]
