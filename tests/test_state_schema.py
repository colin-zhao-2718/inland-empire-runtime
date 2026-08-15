"""State schema parity tests (docs/product_direction.md §7.5)."""

from inland_empire.schemas.state import validate_carry_forward_schema_parity


def test_carry_forward_fields_declared_in_both_schemas():
    assert validate_carry_forward_schema_parity() == []


def test_validator_catches_schema_drift(monkeypatch):
    from inland_empire.core import state as core_state

    monkeypatch.setattr(
        core_state,
        "CARRY_FORWARD_FIELDS",
        frozenset({"does_not_exist_anywhere"}),
    )
    assert "does_not_exist_anywhere" in validate_carry_forward_schema_parity()


def test_agent_state_is_derived_from_pydantic_single_source():
    from inland_empire.core import state as core_state
    from inland_empire.schemas.state import (
        CONSTRUCTOR_ONLY_FIELDS,
        InitialAgentState,
    )

    expected_plain = set(InitialAgentState.model_fields) - CONSTRUCTOR_ONLY_FIELDS
    expected = expected_plain | set(core_state.GRAPH_ACCUMULATOR_FIELDS)
    assert set(core_state.AgentState.__annotations__) == expected


def test_constructor_only_fields_never_enter_graph_state():
    from inland_empire.core import state as core_state
    from inland_empire.schemas.state import CONSTRUCTOR_ONLY_FIELDS

    assert not (set(core_state.AgentState.__annotations__) & CONSTRUCTOR_ONLY_FIELDS)


def test_accumulator_channels_use_list_add_reducer():
    import operator
    from typing import Annotated, get_args, get_origin

    from inland_empire.core import state as core_state

    for name in (
        "messages",
        "skill_outputs",
        "internal_monologues",
        "effect_intents",
    ):
        annotation = core_state.AgentState.__annotations__[name]
        assert get_origin(annotation) is Annotated
        assert get_args(annotation)[1] is operator.add
