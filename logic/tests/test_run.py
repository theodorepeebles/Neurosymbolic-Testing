"""
Tests for run.py: importing it, its command-line options, and derive_ground_truth.
No models needed. Run from logic/pipeline/:  pytest ../tests
"""

import subprocess
import sys

import pytest

import run


def test_import_does_not_start_a_benchmark():
    # A fresh Python process, so nothing is loaded yet. Any output means something ran.
    code = f"import sys; sys.path[:0] = {sys.path!r}; import run"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


# ── command-line options ──────────────────────────────────────────────────────

def test_no_options_runs_the_defaults():
    baselines, model_sets = run.choose_setups([])
    assert baselines == run.DEFAULT_BASELINES
    assert [ms["name"] for ms in model_sets] == run.DEFAULT_PIPELINES


@pytest.mark.parametrize("model, option, think", [
    ("gpt-oss:120b-cloud", "high", "high"),
    ("gemma4:31b-cloud", "on", True),
    ("gemma4:31b-cloud", "off", False),
])
def test_baseline_option_runs_only_that_baseline(model, option, think):
    baselines, model_sets = run.choose_setups(["--baseline", model, "--think", option])
    assert baselines == [{"model": model, "think": think}]
    assert model_sets == []


def test_pipeline_option_runs_only_that_pipeline():
    baselines, model_sets = run.choose_setups(["--pipeline", "SFT-0.6b-v4"])
    assert baselines == []
    assert [ms["name"] for ms in model_sets] == ["SFT_Extraction_Qwen3_0.6b-v4"]


@pytest.mark.parametrize("options, message", [
    (["--baseline", "gemma4:31b-cloud"], "go together"),
    (["--think", "high"], "go together"),
    (["--baseline", "gpt-oss:120b-cloud", "--think", "off"], "--think low or --think high"),
    (["--baseline", "nemotron-3-super:cloud", "--think", "off"], "use --think on"),
    (["--pipeline", "no-such-setup"], "no pipeline setup named"),
])
def test_bad_options_are_rejected(options, message, capsys):
    with pytest.raises(SystemExit):
        run.choose_setups(options)
    assert message in capsys.readouterr().err


# ── derive_ground_truth ───────────────────────────────────────────────────────

ALICE_FIRST = {"type": "before", "left": "Alice", "right": "Bob"}
BOB_FIRST = {"type": "before", "left": "Bob", "right": "Alice"}


@pytest.mark.parametrize("clues, choices, answer", [
    # The clue makes B true and A false.
    ([ALICE_FIRST], {"A": BOB_FIRST, "B": ALICE_FIRST}, "B"),
    # Both choices are true, so there is no single answer.
    ([ALICE_FIRST], {"A": ALICE_FIRST, "B": ALICE_FIRST}, None),
    # The clues contradict each other.
    ([ALICE_FIRST, BOB_FIRST], {"A": BOB_FIRST, "B": ALICE_FIRST}, None),
], ids=["one-answer", "two-answers", "contradiction"])
def test_derive_ground_truth(clues, choices, answer):
    gold = {
        "entities": ["Alice", "Bob"],
        "num_slots": 2,
        "constraints": clues,
        "questions": [{"question_constraints": [], "answer_choices": [
            {"label": label, "type": "must_be_true", "constraints": [claim]}
            for label, claim in choices.items()]}],
    }
    # Without this, a mistake in the puzzle above would also return None.
    run.build_hybrid_schema(["ordering"])(**gold)
    assert run.derive_ground_truth(gold, ["ordering"]) == answer
