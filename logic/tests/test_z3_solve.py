"""
Tests for z3_solve and encode: small puzzles with known answers. No models needed.

Every puzzle has three entities: Alice, Bob and Carol. Run from logic/pipeline/:  pytest ../tests
"""

from types import SimpleNamespace

import pytest

from pipeline import encode, format_constraint, z3_solve
from validators import build_hybrid_schema


# ── short ways to write constraints ───────────────────────────────────────────

def before(left, right):    return {"type": "before", "left": left, "right": right}
def slot(entity, n):        return {"type": "slot_fixed", "entity": entity, "slot": n}
def truthful(entity):       return {"type": "is_truth_teller", "entity": entity}
def deceiver(entity):       return {"type": "is_deceiver", "entity": entity}
def same(*entities):        return {"type": "same_group", "entities": list(entities)}
def group(entity, n):       return {"type": "is_in", "entity": entity, "group": n}
def not_(claim):            return {"type": "not", "claim": claim}
def and_(*claims):          return {"type": "and", "claims": list(claims)}
def or_(*claims):           return {"type": "or", "claims": list(claims)}
def if_then(a, b):          return {"type": "if_then", "antecedent": a, "consequent": b}


def make_puzzle(domains, constraints, questions, num_groups=2):
    """questions: list of (question_constraints, {label: (choice type, choice constraints)})."""
    sizes = {"ordering": {"num_slots": 3}, "grouping": {"num_groups": num_groups}}
    fields = {k: v for d in domains for k, v in sizes.get(d, {}).items()}
    return build_hybrid_schema(domains)(
        entities=["Alice", "Bob", "Carol"],
        constraints=constraints,
        questions=[
            {"question_constraints": extra,
             "answer_choices": [{"label": label, "type": kind, "constraints": claims}
                                for label, (kind, claims) in choices.items()]}
            for extra, choices in questions
        ],
        **fields,
    )


# ── each constraint type and wrapper ──────────────────────────────────────────

# One clue per case.
#   must:     has to follow from the clue. Fails if the clue is encoded too loosely.
#   possible: situations the clue still allows. Fails if it is encoded too strictly.
CASES = {
    "before": dict(
        domain="ordering", clue=before("Alice", "Bob"),
        must=or_(slot("Alice", 1), and_(slot("Alice", 2), slot("Bob", 3))),
        possible=[and_(slot("Alice", 1), slot("Bob", 3))]),
    "immediately_before": dict(
        domain="ordering", clue={"type": "immediately_before", "left": "Alice", "right": "Bob"},
        must=or_(and_(slot("Alice", 1), slot("Bob", 2)), and_(slot("Alice", 2), slot("Bob", 3))),
        possible=[slot("Alice", 1), slot("Alice", 2)]),
    "adjacent": dict(
        domain="ordering", clue={"type": "adjacent", "left": "Alice", "right": "Bob"},
        must=not_(slot("Carol", 2)),
        possible=[before("Alice", "Bob"), before("Bob", "Alice")]),
    "slot_fixed": dict(
        domain="ordering", clue=slot("Alice", 2),
        must=or_(and_(before("Bob", "Alice"), before("Alice", "Carol")),
                 and_(before("Carol", "Alice"), before("Alice", "Bob"))),
        possible=[before("Bob", "Alice"), before("Alice", "Bob")]),
    "is_truth_teller": dict(
        domain="knights_and_knaves", clue=truthful("Alice"),
        must=not_(deceiver("Alice")),
        possible=[truthful("Bob"), deceiver("Bob")]),
    "is_deceiver": dict(
        domain="knights_and_knaves", clue=deceiver("Alice"),
        must=not_(truthful("Alice")),
        possible=[truthful("Bob"), deceiver("Bob")]),
    "same_group": dict(
        domain="grouping", clue=same("Alice", "Bob", "Carol"),
        must=or_(and_(group("Alice", 1), group("Bob", 1), group("Carol", 1)),
                 and_(group("Alice", 2), group("Bob", 2), group("Carol", 2))),
        possible=[group("Alice", 1), group("Alice", 2)]),
    "different_group": dict(
        domain="grouping", num_groups=3,
        clue={"type": "different_group", "entities": ["Alice", "Bob", "Carol"]},
        must=and_(not_(same("Alice", "Bob")), not_(same("Bob", "Carol")), not_(same("Alice", "Carol"))),
        possible=[group("Alice", 1), group("Alice", 3)]),
    "exactly_n": dict(
        domain="grouping",
        clue={"type": "exactly_n", "entities": ["Alice", "Bob", "Carol"], "n": 1, "group": 1},
        must=or_(and_(group("Alice", 1), group("Bob", 2), group("Carol", 2)),
                 and_(group("Alice", 2), group("Bob", 1), group("Carol", 2)),
                 and_(group("Alice", 2), group("Bob", 2), group("Carol", 1))),
        possible=[group("Alice", 1), group("Bob", 1), group("Carol", 1)]),
    "is_in": dict(
        domain="grouping", clue=group("Alice", 2),
        must={"type": "exactly_n", "entities": ["Alice"], "n": 1, "group": 2},
        possible=[group("Bob", 1), group("Bob", 2)]),
    "not": dict(
        domain="knights_and_knaves", clue=not_(truthful("Alice")),
        must=deceiver("Alice"),
        possible=[truthful("Bob")]),
    "and": dict(
        domain="knights_and_knaves", clue=and_(truthful("Alice"), truthful("Bob")),
        must=not_(or_(deceiver("Alice"), deceiver("Bob"))),
        possible=[deceiver("Carol")]),
    "or": dict(   # inclusive: both can be true
        domain="knights_and_knaves", clue=or_(truthful("Alice"), truthful("Bob")),
        must=not_(and_(deceiver("Alice"), deceiver("Bob"))),
        possible=[and_(truthful("Alice"), truthful("Bob")),
                  and_(truthful("Alice"), deceiver("Bob")),
                  and_(deceiver("Alice"), truthful("Bob"))]),
    "if_then": dict(   # one direction only: Bob can be truthful when Alice isn't
        domain="knights_and_knaves", clue=if_then(truthful("Alice"), truthful("Bob")),
        must=not_(and_(truthful("Alice"), deceiver("Bob"))),
        possible=[and_(truthful("Alice"), truthful("Bob")),
                  and_(deceiver("Alice"), truthful("Bob")),
                  and_(deceiver("Alice"), deceiver("Bob"))]),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_constraint_meaning(case):
    choices = {"must": ("must_be_true", [case["must"]])}
    for i, situation in enumerate(case["possible"]):
        choices[f"possible {i}"] = ("could_be_true", [situation])

    result = z3_solve(make_puzzle([case["domain"]], [case["clue"]], [([], choices)],
                                  num_groups=case.get("num_groups", 2)))

    assert result["status"] == "sat"
    assert result["question_results"] == [{label: True for label in choices}]


# ── question types ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("claim, expected", [
    # claim (given: Alice is before Bob)      must_be_true  could_be_true  must_be_false  could_be_false
    pytest.param(before("Alice", "Bob"),      [True,        True,          False,         False], id="certain"),
    pytest.param(slot("Carol", 2),            [False,       True,          False,         True],  id="possible"),
    pytest.param(before("Bob", "Alice"),      [False,       False,         True,          True],  id="impossible"),
])
def test_question_types(claim, expected):
    kinds = ["must_be_true", "could_be_true", "must_be_false", "could_be_false"]
    choices = {kind: (kind, [claim]) for kind in kinds}

    result = z3_solve(make_puzzle(["ordering"], [before("Alice", "Bob")], [([], choices)]))

    assert result["question_results"] == [dict(zip(kinds, expected))]


def test_question_condition_does_not_leak_into_next_question():
    choices = {"A": ("could_be_true", [slot("Alice", 2)])}
    result = z3_solve(make_puzzle(["ordering"], [], [
        ([slot("Alice", 1)], choices),   # "If Alice is first, ..."
        ([], choices),                   # the same question without the condition
    ]))
    assert result["question_results"] == [{"A": False}, {"A": True}]


# ── contradictions and bad input ──────────────────────────────────────────────

def test_contradiction_names_the_conflicting_clues():
    puzzle = make_puzzle(["ordering", "knights_and_knaves"],
                         [before("Alice", "Bob"), truthful("Carol"), before("Bob", "Alice")], [])
    result = z3_solve(puzzle)

    first, unrelated, second = [format_constraint(c) for c in puzzle.constraints]
    assert result["status"] == "unsat"
    assert set(result["unsat_core"]) == {first, second}


def test_encode_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown constraint type"):
        encode(SimpleNamespace(type="nonsense"), {})
