"""
Local testing harness for a trained extraction model.

Reads the held-out test set (sft_test.jsonl), runs each problem through the NS
pipeline with the trained model, compares the model's extraction against the gold
extraction stored in the row, and logs a full per-row comparison into sft_test.db.

When every row has been processed, sft_test.db is fully populated for analysis.

    python run.py --baseline gpt-oss:120b-cloud --think high               a direct-LLM baseline
    python run.py --pipeline SFT-0.6b-v4 --classifier on --rag off         a MODEL_SETS entry
    python run.py --pipeline SFT-0.6b-v4 --classifier on --rag off --lsat  the same, on real LSAT questions

There are no default setups: each run needs --baseline, --pipeline or both.
Optional: --limit 5 runs only the first 5 puzzles, and --no-resume starts over instead of
continuing a stopped run. The logging settings are constants below. Importing this file runs nothing.
"""

import argparse
import time
import json
import os
import uuid
import traceback
from functools import partial

from pipeline import (
    run_ns_pipeline, baseline_llm_solve, constraint_type_counts,
    extract_logic_problem, z3_solve, new_usage,
)
from pricing import cost
from validators import build_hybrid_schema
from logger import init_db, log_attempt
from benchmark_logger import (start_benchmark_file, resume_benchmark_file, load_benchmark_file, log_benchmark,
                              pipeline_filename, baseline_filename, BENCHMARK_DIR, BENCHMARK_RAG_DIR,
                              BENCHMARK_LSAT_DIR)
import eval_metrics
import attribution

# ── CONFIG ─────────────────────────────────────────────────────────────────────
# Puzzles without gold JSON (LSAT) are never logged to the DB, which compares against it.
LOG_TO_DB = False

# Write one JSONL file per setup (pipeline model set / baseline) to data/benchmark_runs/
# (benchmark_runs_rag/ with --rag on, benchmark_runs_lsat/ with --lsat), one line per problem. Summarize with: python ../plots/benchmark_summary.py FILE.jsonl [FILE.jsonl ...]
LOG_TO_BENCHMARK = True

TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sft_test.jsonl")
LSAT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ar_lsat_test.json")

# Pipeline setups that --pipeline can pick, by "name" or "short".
MODEL_SETS = [
    {
        "name": "qwen3:0.6b",
        "classifier_llm": "qwen3:8b",
        "extraction_llm": "qwen3:0.6b",
        "formatting_llm": "qwen3:8b",
    },
    {
        "name": "SFT_Extraction_Qwen3_0.6b-v4",
        "short": "SFT-0.6b-v4",   # used in the benchmark filename
        "classifier_llm": "qwen3:4b-q4_K_M",  # see tests/classifier_compare_results.md
        "extraction_llm": "SFT_Extraction_Qwen3_0.6b-v4",
        "formatting_llm": "qwen3:8b",
    },
]

THINK_OPTIONS = {"on": True, "off": False, "low": "low", "high": "high"}

# Models extracted with finetuned=True (minimal FT_EXTRACTION_SYSTEM prompt, raw JSON).
# All others use the default rich domain-specific prompt with examples.
FINETUNED_MODELS = {"SFT_Extraction_Qwen3_0.6b-v4"}


def load_test_set(path: str, limit=None) -> list[dict]:
    """Load rows from sft_test.jsonl. Each row: problem_text, active_domains, and the
    extracted_json (gold), the correct "answer" letter, or both."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # active_domains / extracted_json are stored as JSON strings
            if isinstance(row.get("active_domains"), str):
                row["active_domains"] = json.loads(row["active_domains"])
            if isinstance(row.get("extracted_json"), str):
                row["gold"] = json.loads(row["extracted_json"])
            else:
                row["gold"] = row.get("extracted_json")
            rows.append(row)
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_lsat(path: str, limit=None) -> list[dict]:
    """Load the LSAT games as one row per question, in the same format as load_test_set.
    They have an answer letter, but no gold extraction or domains."""
    if not os.path.exists(path):
        raise SystemExit("The LSAT questions aren't downloaded yet. Run: python ../data/download_lsat.py")
    with open(path, encoding="utf-8") as f:
        games = json.load(f)
    rows = []
    for game in games:
        for q in game["questions"]:
            options = "\n".join(f"{label}) {text}" for label, text in zip("ABCDE", q["options"]))
            rows.append({
                "run_id":         q["id"],
                "problem_text":   f"{game['passage']} {q['question']}\n{options}",
                "active_domains": None,
                "gold":           None,
                "answer":         q["answer"],
            })
    if limit is not None:
        rows = rows[:limit]
    return rows


def usage_line(label: str, model: str, usage: dict) -> str:
    """One printable line of tokens + cost for a stage. Missing prices print as 'no price'."""
    try:
        cost_str = f"${cost(model, usage['in_tok'], usage['out_tok']):.6f}"
    except (KeyError, ValueError):
        cost_str = "no price"
    return (f"  {label:<11} [{model}]  in: {usage['in_tok']}  out: {usage['out_tok']}  "
            f"cost: {cost_str}")


def derive_ground_truth(gold: dict, active_domains: list[str]):
    """Z3-solve the gold extraction to recover the correct answer label.

    Returns the single verified choice label, or None if the gold puzzle is UNSAT
    or doesn't resolve to exactly one verified label. Source-agnostic: works for
    any dataset row regardless of which generator produced it.
    """
    try:
        gold_lp = build_hybrid_schema(active_domains)(**gold)
        res = z3_solve(gold_lp)
        if res.get("status") != "sat" or not res.get("question_results"):
            return None
        verified = [l for l, v in res["question_results"][0].items() if v]
        return verified[0] if len(verified) == 1 else None
    except Exception:
        return None


def correct_answer(row: dict) -> str | None:
    """The row's correct label: its stored answer letter, or Z3's answer to its gold extraction.
    If the row has both, they must agree."""
    stored = row.get("answer")
    if row["gold"] is None:
        return stored
    solved = derive_ground_truth(row["gold"], row["active_domains"])
    if stored is not None and stored != solved:
        raise ValueError(f"row {row.get('run_id')}: the stored answer is {stored}, "
                         f"but Z3 gets {solved} from the gold extraction")
    return solved


def baseline_label(b: dict) -> str:
    return f"{b['model']} (think={b['think']})"


def find_model_set(name: str) -> dict | None:
    """The MODEL_SETS entry with this "name" or "short"."""
    return next((ms for ms in MODEL_SETS if name in (ms["name"], ms.get("short"))), None)


def think_problem(model: str, think) -> str | None:
    """Why this model can't run with this think setting, or None if it can. These models ignore
    the setting, so the results file would be labeled with a mode that wasn't used."""
    if model.startswith("gpt-oss") and think in (True, False):
        return "gpt-oss can't turn thinking on or off: use --think low or --think high"
    if model.startswith("nemotron") and think is False:
        return "nemotron always thinks: use --think on"
    return None


def positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise ValueError
    return n


def choose_setups(argv: list[str] | None = None) -> tuple[list[dict], list[dict], argparse.Namespace]:
    """Read the command-line options and return (baselines, model_sets, args).
    Each model set gets "use_classifier" and "use_rag" keys from --classifier and --rag.
    args has the options that apply to the whole run: lsat, limit and resume."""
    parser = argparse.ArgumentParser(
        description="Score the pipeline, a direct-LLM baseline, or both on the test set.")
    parser.add_argument("--baseline", metavar="MODEL", help="run this direct-LLM baseline (needs --think)")
    parser.add_argument("--think", choices=THINK_OPTIONS, help="thinking mode for --baseline")
    parser.add_argument("--pipeline", metavar="NAME", help="run this MODEL_SETS entry (needs --classifier and --rag)")
    parser.add_argument("--classifier", choices=["on", "off"],
                        help="for --pipeline. on: the classifier predicts each puzzle's domains. "
                             "off: use the ground-truth domains from the test set")
    parser.add_argument("--rag", choices=["on", "off"],
                        help="for --pipeline. on: put the 3 most similar training puzzles in the prompt "
                             "(see rag.py). off: use the static examples. Fine-tuned models need off")
    parser.add_argument("--lsat", action="store_true",
                        help="use real LSAT questions (get them with data/download_lsat.py)")
    parser.add_argument("--limit", type=positive_int, metavar="N", help="run only the first N puzzles (default: all)")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="empty each setup's results file and start over "
                             "(default: keep it and skip the puzzles already in it)")
    args = parser.parse_args(argv)

    if (args.baseline is None) != (args.think is None):
        parser.error("--baseline and --think go together")
    if args.pipeline is not None and (args.classifier is None or args.rag is None):
        parser.error("--pipeline needs --classifier and --rag")
    if args.pipeline is None and (args.classifier is not None or args.rag is not None):
        parser.error("--classifier and --rag only go with --pipeline")
    if args.baseline is None and args.pipeline is None:
        parser.error("nothing to run: use --pipeline, --baseline or both")
    if args.lsat and args.classifier == "off":
        parser.error("--lsat needs --classifier on: LSAT questions have no ground-truth domains")

    baselines, model_sets = [], []
    if args.baseline is not None:
        think = THINK_OPTIONS[args.think]
        problem = think_problem(args.baseline, think)
        if problem:
            parser.error(problem)
        baselines = [{"model": args.baseline, "think": think}]
    if args.pipeline is not None:
        ms = find_model_set(args.pipeline)
        if ms is None:
            names = ", ".join(m.get("short") or m["name"] for m in MODEL_SETS)
            parser.error(f"no pipeline setup named {args.pipeline!r} (choose from: {names})")
        if args.rag == "on" and ms["extraction_llm"] in FINETUNED_MODELS:
            parser.error(f"{args.pipeline} is fine-tuned and doesn't use prompt examples: use --rag off")
        model_sets = [{**ms, "use_classifier": args.classifier == "on", "use_rag": args.rag == "on"}]
    return baselines, model_sets, args


def open_benchmarks(baselines: list[dict], model_sets: list[dict], lsat: bool, resume: bool) -> tuple[dict, dict]:
    """Open one benchmark file per setup. Returns (paths, done_ids), both keyed by setup label.
    With resume, existing results are kept and done_ids holds the problems already in each file."""
    paths, done_ids = {}, {}

    def open_one(label: str, filename: str, benchmark_dir: str) -> None:
        if resume:
            paths[label], done_ids[label] = resume_benchmark_file(filename, benchmark_dir)
        else:
            paths[label], done_ids[label] = start_benchmark_file(filename, benchmark_dir), set()

    for ms in model_sets:
        cls = ms["classifier_llm"] if ms["use_classifier"] else None
        name = (ms.get("short") or ms["name"]) + ("-RAG" if ms["use_rag"] else "")
        open_one(ms["name"], pipeline_filename(name, cls),
                 BENCHMARK_LSAT_DIR if lsat else BENCHMARK_RAG_DIR if ms["use_rag"] else BENCHMARK_DIR)
    for b in baselines:
        open_one(baseline_label(b), baseline_filename(b["model"], b["think"]),
                 BENCHMARK_LSAT_DIR if lsat else BENCHMARK_DIR)
    for label, p in paths.items():
        print(f"Benchmark log: {os.path.normpath(p)}  ({len(done_ids[label])} already done)")
    return paths, done_ids


def run_baseline(b: dict, problem: str, run_id: str, gt: str | None, benchmark_path: str | None) -> bool:
    """Ask one LLM to answer one problem directly, and log it. Returns whether it was right.
    Baseline results are never logged to the DB, even when LOG_TO_DB is on."""
    label = baseline_label(b)
    t0 = time.time()
    baseline_usage = new_usage()
    baseline_answer, baseline_error, _baseline_raw = baseline_llm_solve(
        problem, model=b["model"], think=b["think"], usage=baseline_usage)
    baseline_ms = int((time.time() - t0) * 1000)
    baseline_correct = (
        baseline_answer is not None and gt is not None
        and baseline_answer.upper() == gt.upper()
    )
    print(f"  Baseline [{label}]: answer {baseline_answer}  correct: {baseline_correct}  "
          f"({baseline_ms} ms)" + (f"  note: {baseline_error}" if baseline_error else ""))
    print(usage_line("Baseline", b["model"], baseline_usage))

    if benchmark_path:
        log_benchmark(benchmark_path, {
            "problem_id":     run_id,
            "answer":         baseline_answer,
            "correct_answer": gt,
            "correct":        baseline_correct,
            "in_tok":         baseline_usage["in_tok"],
            "out_tok":        baseline_usage["out_tok"],
            "time_ms":        baseline_ms,
            "error":          baseline_error,
            "model":          b["model"],
        })
    return baseline_correct


def run_pipeline(ms: dict, row: dict, run_id: str, gt: str | None, benchmark_path: str | None) -> bool:
    """Run one pipeline setup on one test row, compare its extraction to the gold one (if any), and log it.
    Returns whether the final answer was right."""
    problem        = row["problem_text"]
    active_domains = row["active_domains"]
    gold           = row["gold"]
    use_classifier = ms["use_classifier"]

    print(f"  --- NS extract [{ms['name']}] ---")

    extract_fn = partial(
        extract_logic_problem,
        model=ms["extraction_llm"],
        finetuned=ms["extraction_llm"] in FINETUNED_MODELS,
        rag=ms["use_rag"],
    )

    error_tb = None
    t0 = time.time()
    try:
        ns = run_ns_pipeline(
            problem,
            extract_fn,
            active_domains=active_domains,
            use_ground_truth_domains=not use_classifier,
            classifier_model=ms["classifier_llm"],
            formatter_model=ms["formatting_llm"],
            verbalize=True,
        )
    except Exception:
        error_tb = traceback.format_exc()
        ns = {"extracted": None, "z3_status": None, "question_results": None,
              "llm_calls": 0, "unmatched_errors": [], "formatted_output": None,
              "extraction_raw": None,
              "classifier_usage": new_usage(), "extraction_usage": new_usage()}
    gen_ms = int((time.time() - t0) * 1000)

    # Did the model land on exactly the right answer?
    ns_correct = False
    if ns.get("question_results"):
        first_q = ns["question_results"][0]
        correct_labels = [label for label, verified in first_q.items() if verified]
        if len(correct_labels) == 1 and gt is not None:
            ns_correct = correct_labels[0].upper() == gt.upper()

    extracted_obj  = ns.get("extracted")
    extracted_dict = extracted_obj.model_dump() if extracted_obj else None
    # Store with nested evidence_text stripped (kept only on top-level constraints), matching
    # how gold is serialized — model_dump_json would otherwise emit "evidence_text": null on
    # every nested wrapper child. extracted_dict (above) stays unstripped for metrics/attribution.
    extracted_json = (json.dumps(eval_metrics.strip_problem_nested_evidence(extracted_obj.model_dump()))
                      if extracted_obj else None)
    counts         = constraint_type_counts(extracted_obj) if extracted_obj else None
    z3_status      = ns.get("z3_status")

    metrics = {}
    if gold is not None:
        metrics = eval_metrics.build_comparison_metrics(
            gold, extracted_dict, active_domains, problem
        )

    # Attribute each extracted constraint to a span of the problem text.
    # Option A (LLM evidence_text) when present, else entity-filtered BM25 fallback.
    attribution_methods = attribution_spans = None
    if extracted_dict is not None:
        attribution_methods, attribution_spans = attribution.build_attribution(
            extracted_dict, problem
        )

    db_row = {
        "run_id":                run_id,
        "attempt_number":        1,
        "extraction_model_name": ms["name"],
        "environment":           "controlled",
        "problem_text":          problem,
        "active_domains":        active_domains,
        "prompt_token_count":    None,
        **metrics,
        # Gold extraction, stored alongside the model's output so the DB is self-contained
        # (decoupled from sft_test.jsonl). Keep the dataset's raw string verbatim for diff
        # fidelity; fall back to serialising the parsed gold dict.
        "expected_json":         (row["extracted_json"]
                                  if isinstance(row.get("extracted_json"), str)
                                  else (json.dumps(gold) if gold is not None else None)),
        "extracted_json":        extracted_json,
        "schema_valid":          extracted_obj is not None,
        "constraint_type_counts": counts,
        "z3_result":             z3_status.upper() if z3_status else ("ERROR" if error_tb else None),
        "answer_correct":        ns_correct,
        "ground_truth_answer":   gt,
        "error_traceback":       error_tb,
        "completion_token_count": None,
        "generation_time_ms":    gen_ms,
        "attribution_methods":   attribution_methods,
        "attribution_spans":     attribution_spans,
    }
    if LOG_TO_DB and gold is not None:
        log_attempt(db_row)

    if benchmark_path:
        cls_usage, ext_usage = ns["classifier_usage"], ns["extraction_usage"]
        verified = ([l for l, v in ns["question_results"][0].items() if v]
                    if ns.get("question_results") else [])
        predicted_domains = classifier_correct = None
        if use_classifier:
            predicted_domains = ns.get("active_domains")  # missing if the classifier failed
            if active_domains is not None:
                classifier_correct = (predicted_domains is not None
                                      and set(predicted_domains) == set(active_domains))
        formatted = ns.get("formatted_output") or ""
        log_benchmark(benchmark_path, {
            "problem_id":         run_id,
            # One verified label is the answer; several (ambiguous extraction) are joined.
            "answer":             ",".join(verified) or None,
            "correct_answer":     gt,
            "correct":            ns_correct,
            "in_tok":             cls_usage["in_tok"] + ext_usage["in_tok"],
            "out_tok":            cls_usage["out_tok"] + ext_usage["out_tok"],
            "time_ms":            gen_ms,
            "error":              error_tb or (formatted if formatted.startswith("ERROR") else None),
            "predicted_domains":  predicted_domains,
            "correct_domains":    active_domains,
            "classifier_correct": classifier_correct,
            "classifier_model":   ms["classifier_llm"] if use_classifier else None,
            "cls_in_tok":         cls_usage["in_tok"],
            "cls_out_tok":        cls_usage["out_tok"],
            "extraction_model":   ms["extraction_llm"],
            "ext_in_tok":         ext_usage["in_tok"],
            "ext_out_tok":        ext_usage["out_tok"],
            "z3_status":          z3_status,
        })

    print(f"  Z3: {z3_status} \n correct: {ns_correct}  "
          f"exact_global_match: {metrics.get('exact_global_constraint_match')} \n  ({gen_ms} ms)")
    if use_classifier:
        print(usage_line("Classifier", ms["classifier_llm"], ns["classifier_usage"]))
    print(usage_line("Extraction", ms["extraction_llm"], ns["extraction_usage"]))
    if ns.get("formatted_output"):
        print("  --- Explanation ---")
        print(ns["formatted_output"])
    return ns_correct


def print_summary(labels: list[str], correct: dict, total: int, benchmark_paths: dict) -> None:
    """Accuracy of each setup. correct[label] is the number right this session, out of total."""
    print(f"\n{'='*60}")
    print(f"TEST SUMMARY  ({'logged to sft_test.db' if LOG_TO_DB else 'DB logging disabled'})")
    print(f"{'='*60}")
    print(f"  Examples run this session : {total}")
    print()

    col_w = max((len(label) for label in labels), default=10) + 2
    header = f"  {'Model':<{col_w}}  {'Correct':<10}  Accuracy"
    print(header)
    print(f"  {'-'*len(header.strip())}")

    for label in labels:
        count, n = correct[label], total
        # With benchmark logging on, count from the setup's file so a resumed run reports every
        # problem in the file, not just the ones run this session.
        if label in benchmark_paths:
            rows = load_benchmark_file(benchmark_paths[label])
            count, n = sum(1 for r in rows if r["correct"]), len(rows)
        pct = (count / n * 100) if n else 0
        print(f"  {label:<{col_w}}  {f'{count}/{n}':<10}  {pct:.1f}%")

    if benchmark_paths:
        print("\nCompare runs with:")
        print("  python ../plots/benchmark_summary.py " + " ".join(os.path.relpath(p).replace(os.sep, "/") for p in benchmark_paths.values()))


def main(argv: list[str] | None = None) -> None:
    baselines, model_sets, args = choose_setups(argv)
    labels = [ms["name"] for ms in model_sets] + [baseline_label(b) for b in baselines]

    # Load the puzzles first, so a missing LSAT file stops the run before anything is created.
    test_rows = load_lsat(LSAT_PATH, args.limit) if args.lsat else load_test_set(TEST_SET_PATH, args.limit)
    if LOG_TO_DB:
        init_db()
    benchmark_paths, done_ids = (open_benchmarks(baselines, model_sets, args.lsat, args.resume)
                                 if LOG_TO_BENCHMARK else ({}, {}))

    correct = {label: 0 for label in labels}
    problems_run = 0

    for i, row in enumerate(test_rows, 1):
        run_id = row.get("run_id") or uuid.uuid4().hex

        # Setups that still need this problem (all of them unless resuming).
        todo = [label for label in labels if run_id not in done_ids.get(label, set())]
        if not todo:
            print(f"[{i}/{len(test_rows)}] already done, skipping")
            continue

        gt = correct_answer(row)
        print(f"\n[{i}/{len(test_rows)}]")
        print(f"  Problem: {row['problem_text']}")

        for b in baselines:
            label = baseline_label(b)
            if label in todo:
                correct[label] += run_baseline(b, row["problem_text"], run_id, gt, benchmark_paths.get(label))
        for ms in model_sets:
            label = ms["name"]
            if label in todo:
                correct[label] += run_pipeline(ms, row, run_id, gt, benchmark_paths.get(label))
        problems_run += 1

    print_summary(labels, correct, problems_run, benchmark_paths)


if __name__ == "__main__":
    main()
