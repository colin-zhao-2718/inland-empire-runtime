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
