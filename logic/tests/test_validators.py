"""Tests for build_hybrid_schema: what the model is, and is not, allowed to output."""

import pytest
from pydantic import ValidationError

from validators import build_hybrid_schema


def ordering_puzzle(constraint):
    """Validate one constraint inside an otherwise valid ordering-only puzzle."""
    return build_hybrid_schema(["ordering"])(
        entities=["Alice", "Bob"], num_slots=2, constraints=[constraint], questions=[])


DECEIVER = {"type": "is_deceiver", "entity": "Alice"}   # knights and knaves, so not allowed here
SLOT_WITH_EXTRA_FIELD = {"type": "slot_fixed", "entity": "Alice", "slot": 1, "left": "Bob"}


@pytest.mark.parametrize("constraint", [
    {"type": "before", "left": "Alice", "right": "Bob"},
    {"type": "slot_fixed", "entity": "Alice", "slot": 1},
    {"type": "not", "claim": {"type": "slot_fixed", "entity": "Alice", "slot": 1}},
], ids=["before", "slot_fixed", "inside a not"])
def test_accepts_valid_constraint(constraint):
    puzzle = ordering_puzzle(constraint)
    assert puzzle.constraints[0].type == constraint["type"]


@pytest.mark.parametrize("constraint, error", [
    pytest.param(DECEIVER, "union_tag_invalid", id="inactive puzzle type"),
    pytest.param({"type": "not", "claim": DECEIVER}, "union_tag_invalid", id="inactive type inside a not"),
    pytest.param(SLOT_WITH_EXTRA_FIELD, "extra_forbidden", id="wrong field"),
    pytest.param({"type": "not", "claim": SLOT_WITH_EXTRA_FIELD}, "extra_forbidden", id="wrong field inside a not"),
])
def test_rejects_invalid_constraint(constraint, error):
    with pytest.raises(ValidationError) as caught:
        ordering_puzzle(constraint)
    assert [e["type"] for e in caught.value.errors()] == [error]
