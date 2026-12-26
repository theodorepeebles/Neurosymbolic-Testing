"""
Tests for run.py: importing it, its command-line options, finding the correct answer, and loading LSAT questions.
No models needed. Run from logic/pipeline/:  pytest ../tests
"""

import json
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

SFT = ["--pipeline", "SFT-0.6b-v4", "--classifier", "on", "--rag", "off"]


@pytest.mark.parametrize("model, option, think", [
    ("gpt-oss:120b-cloud", "high", "high"),
    ("gemma4:31b-cloud", "on", True),
    ("gemma4:31b-cloud", "off", False),
])
def test_baseline_option_runs_only_that_baseline(model, option, think):
    baselines, model_sets, _ = run.choose_setups(["--baseline", model, "--think", option])
    assert baselines == [{"model": model, "think": think}]
    assert model_sets == []


@pytest.mark.parametrize("classifier", ["on", "off"])
@pytest.mark.parametrize("rag", ["on", "off"])
def test_pipeline_option_runs_only_that_pipeline(classifier, rag):
    baselines, model_sets, _ = run.choose_setups(
        ["--pipeline", "qwen3:0.6b", "--classifier", classifier, "--rag", rag])
    assert baselines == []
    assert [(ms["name"], ms["use_classifier"], ms["use_rag"]) for ms in model_sets] == [
        ("qwen3:0.6b", classifier == "on", rag == "on")]


def test_optional_settings():
    _, _, args = run.choose_setups(SFT)
    assert (args.lsat, args.limit, args.resume) == (False, None, True)
    _, _, args = run.choose_setups(SFT + ["--lsat", "--limit", "5", "--no-resume"])
    assert (args.lsat, args.limit, args.resume) == (True, 5, False)


def test_pipeline_and_baseline_combine():
    baselines, model_sets, _ = run.choose_setups(SFT + ["--baseline", "gemma4:31b-cloud", "--think", "on"])
    assert len(baselines) == len(model_sets) == 1


@pytest.mark.parametrize("classifier, rag, lsat, path", [
    ("off", "off", False, "std/ns__qwen3-0.6b__cls-gt.jsonl"),
    ("on",  "off", False, "std/ns__qwen3-0.6b__cls-qwen3-8b.jsonl"),
    ("off", "on",  False, "rag/ns__qwen3-0.6b-RAG__cls-gt.jsonl"),
    ("on",  "off", True,  "lsat/ns__qwen3-0.6b__cls-qwen3-8b.jsonl"),
    ("on",  "on",  True,  "lsat/ns__qwen3-0.6b-RAG__cls-qwen3-8b.jsonl"),
])
def test_each_setup_has_its_own_results_file(classifier, rag, lsat, path, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "BENCHMARK_DIR", str(tmp_path / "std"))
    monkeypatch.setattr(run, "BENCHMARK_RAG_DIR", str(tmp_path / "rag"))
    monkeypatch.setattr(run, "BENCHMARK_LSAT_DIR", str(tmp_path / "lsat"))
    _, model_sets, _ = run.choose_setups(["--pipeline", "qwen3:0.6b", "--classifier", classifier, "--rag", rag])
    run.open_benchmarks([], model_sets, lsat, resume=True)
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.jsonl")] == [path]


@pytest.mark.parametrize("resume, done", [(True, {"p1"}), (False, set())])
def test_resume_keeps_earlier_results(resume, done, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "BENCHMARK_DIR", str(tmp_path))
    earlier = tmp_path / "baseline__any__think-on.jsonl"
    earlier.write_text('{"problem_id": "p1"}\n', encoding="utf-8")
    baseline = {"model": "any", "think": True}
    _, done_ids = run.open_benchmarks([baseline], [], lsat=False, resume=resume)
    assert done_ids == {run.baseline_label(baseline): done}
    assert (earlier.read_text(encoding="utf-8") == "") == (not resume)


@pytest.mark.parametrize("options, message", [
    ([], "nothing to run"),
    (["--lsat"], "nothing to run"),
    (["--baseline", "gemma4:31b-cloud"], "--baseline and --think go together"),
    (["--think", "high"], "--baseline and --think go together"),
    (["--pipeline", "SFT-0.6b-v4"], "--pipeline needs --classifier and --rag"),
    (["--pipeline", "SFT-0.6b-v4", "--classifier", "on"], "--pipeline needs --classifier and --rag"),
    (["--pipeline", "SFT-0.6b-v4", "--rag", "off"], "--pipeline needs --classifier and --rag"),
    (["--classifier", "on"], "only go with --pipeline"),
    (["--rag", "off"], "only go with --pipeline"),
    (["--pipeline", "SFT-0.6b-v4", "--classifier", "off", "--rag", "off", "--lsat"], "--lsat needs --classifier on"),
    (["--pipeline", "SFT-0.6b-v4", "--classifier", "on", "--rag", "on"], "use --rag off"),
    (SFT + ["--limit", "0"], "argument --limit"),
    (["--baseline", "gpt-oss:120b-cloud", "--think", "off"], "--think low or --think high"),
    (["--baseline", "nemotron-3-super:cloud", "--think", "off"], "use --think on"),
    (["--pipeline", "no-such-setup", "--classifier", "on", "--rag", "off"], "no pipeline setup named"),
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


# ── correct_answer ────────────────────────────────────────────────────────────

# Z3's answer to this one is B.
GOLD = {
    "entities": ["Alice", "Bob"],
    "num_slots": 2,
    "constraints": [ALICE_FIRST],
    "questions": [{"question_constraints": [], "answer_choices": [
        {"label": "A", "type": "must_be_true", "constraints": [BOB_FIRST]},
        {"label": "B", "type": "must_be_true", "constraints": [ALICE_FIRST]}]}],
}


@pytest.mark.parametrize("row, answer", [
    ({"gold": GOLD, "active_domains": ["ordering"]}, "B"),
    ({"gold": None, "active_domains": None, "answer": "E"}, "E"),
    ({"gold": GOLD, "active_domains": ["ordering"], "answer": "B"}, "B"),
], ids=["gold-only", "letter-only", "both"])
def test_correct_answer(row, answer):
    assert run.correct_answer(row) == answer


def test_stored_answer_must_match_the_gold_extraction():
    with pytest.raises(ValueError, match="stored answer is A, but Z3 gets B"):
        run.correct_answer({"gold": GOLD, "active_domains": ["ordering"], "answer": "A"})


# ── LSAT ──────────────────────────────────────────────────────────────────────

def test_load_lsat_makes_one_row_per_question(tmp_path):
    # Made up, in the format of ar_lsat_test.json.
    path = tmp_path / "lsat.json"
    path.write_text(json.dumps([{"passage": "Two people stand in a line.", "questions": [
        {"id": "g1_1", "question": "Who is first?", "options": ["v", "w", "x", "y", "z"], "answer": "E"},
        {"id": "g1_2", "question": "Who is last?", "options": ["v", "w", "x", "y", "z"], "answer": "A"},
    ]}]), encoding="utf-8")

    rows = run.load_lsat(path)
    assert [(r["run_id"], r["answer"]) for r in rows] == [("g1_1", "E"), ("g1_2", "A")]
    assert rows[0]["problem_text"] == "Two people stand in a line. Who is first?\nA) v\nB) w\nC) x\nD) y\nE) z"
    assert len(run.load_lsat(path, limit=1)) == 1


def test_missing_lsat_file_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="download_lsat.py"):
        run.load_lsat(tmp_path / "missing.json")


@pytest.mark.parametrize("response", ["ANSWER: E", "A is ruled out, so it is E"])
def test_baseline_can_answer_e(monkeypatch, response):
    monkeypatch.setattr("pipeline.ask_llm", lambda **kwargs: response)
    assert run.baseline_llm_solve("puzzle", model="any")[0] == "E"
