# Neurosymbolic Testing

## ▶ [Live demo](https://ns-logic-demo-ncmfaambza-uc.a.run.app)

Watch the pipeline solve 10 test puzzles step by step: each sentence becomes a formal rule, and the solver proves every answer choice right or wrong.

---

**A fine-tuned 0.6B extractor + Z3 solver (with a 4B puzzle-type classifier) scores 91.1% on 101 held-out logic puzzles, beating gpt-oss-120b at low reasoning (78.2%, p = 0.004) at 2.8× lower cost per correct answer.**

![Accuracy and cost per problem, side by side](logic/data/plots/5_accuracy_and_cost.png)

![Accuracy vs. cost per problem](logic/data/plots/1_accuracy_vs_cost.png)

## Results

101 held-out logic puzzles (ordering, grouping, knights and knaves) from [sft_test.jsonl](logic/data/sft_test.jsonl). The baseline models answer each puzzle directly.

| Model · reasoning | Params (active) | Accuracy | Correct | Avg tokens in / out | Cost / problem | Cost / correct | p vs. pipeline |
|---|---|---|---|---|---|---|---|
| nemotron-3-nano-30b · on | 31.6B (3.2B) | 99.0% | 100 / 101 | 277 / 20,520 | $0.0049 | $0.0050 (32×) | 0.021 |
| gpt-oss-120b · high | 117B (5.1B) | 98.0% | 99 / 101 | 331 / 8,143 | $0.0049 | $0.0050 (32×) | 0.039 |
| nemotron-3-super · on | 120.6B (12.7B) | 97.0% | 98 / 101 | 277 / 5,943 | $0.0036 | $0.0037 (24×) | 0.146 |
| gemma4-31b · off | 31B (dense) | 92.1% | 93 / 101 | 272 / 856 | $0.00038 | $0.00041 (2.7×) | 1.000 |
| **NS pipeline** | **0.6B + 4B** | **91.1%** | **92 / 101** | **639 / 770** | **$0.00014** | **$0.00016** | — |
| gemma4-31b · on | 31B (dense) | 88.1% | 89 / 101 | 270 / 6,888 | $0.0028 | $0.0032 (20×) | 0.629 |
| gpt-oss-120b · low | 117B (5.1B) | 78.2% | 79 / 101 | 331 / 476 | $0.00034 | $0.00043 (2.8×) | 0.004 |
| gpt-oss-20b · low | 21B (3.6B) | 69.3% | 70 / 101 | 331 / 531 | $0.00018 | $0.00026 (1.7×) | <0.001 |

Output tokens include thinking tokens. "Cost / correct" in brackets is the multiple of the pipeline's. The p-value is an exact McNemar test on the same 101 puzzles; below 0.05 means the gap is unlikely to be chance. Full table with 95% intervals: [results.txt](logic/data/plots/results.txt).

**Reading the results**

- **Where the pipeline wins:** it beats gpt-oss-120b (low) and gpt-oss-20b (low), both by a significant margin. It is statistically tied with gemma4-31b, with thinking on or off, at 2.7–20× lower cost per correct answer.
- **Where bigger models win:** with reasoning on high, gpt-oss-120b, nemotron-3-super and nemotron-3-nano reach 97–99%. That takes 6k–21k output tokens per problem (vs. 770) and costs 24–32× more per correct answer.
- **Active parameters:** gpt-oss-120b is a mixture-of-experts model that runs about 5.1B parameters per token, close to the pipeline's 4.6B total. The model doing the hard part of the pipeline, extraction, is 0.6B.
- **Tokens vs. cost:** the pipeline uses more tokens than gpt-oss-120b (low), 1,409 vs. 807 per problem, but those tokens run on much smaller models, so they cost less. Token counts are only roughly comparable across models, since each uses a different tokenizer.

**Caveats**

- **Chance level:** 73 of the 101 puzzles have two answer choices, so random guessing scores about 45%.
- **Test set:** the puzzles come from the same generator as the training data, so they are in-distribution for the fine-tuned model, but none of the 101 were in its training data. The baseline models answer zero-shot.
- **Pipeline cost is estimated:** the pipeline runs locally, so it is priced at public API rates for its base models (Qwen3-0.6B on Fireworks, Qwen3-4B on Nebius). Baselines use Ollama Cloud list prices. All prices: [model_specs.txt](logic/data/plots/model_specs.txt).

## Why these puzzles

The three puzzle types are modeled on the logic games in the LSAT's Analytical Reasoning section, which tests deduction from a fixed set of rules:

- **Ordering:** place people in positions from clues like "Amy is before Olga." This is the LSAT's sequencing game.
- **Grouping:** assign people to groups under inclusion and exclusion rules. This is the LSAT's other main game type.
- **Knights and knaves:** truth-tellers and liars whose statements constrain each other. This classic puzzle adds conditional and self-referential logic.

74 of the 101 test puzzles combine two or three types. Each puzzle has one provably correct answer, and the answer choices take the LSAT's form ("must be true", "could be false"). The puzzles take careful multi-step reasoning for an LLM, but Z3 can check every answer exactly.

## How it works

```mermaid
flowchart LR
    A["Puzzle text"] --> B["Classifier<br/>Qwen3-4B<br/>picks puzzle types"]
    B --> C["JSON schema<br/>for just those types"]
    C --> D["Fine-tuned Qwen3-0.6B<br/>extracts constraints<br/>(constrained decoding)"]
    D --> E["Z3 solver<br/>tests each answer choice"]
    E --> F["Answer<br/>+ explanation"]
```

The language model only translates the puzzle into structured constraints, and Z3 does the reasoning. Constrained decoding against a schema narrowed to the puzzle's types limits what the model can get wrong, which is what makes 0.6B enough. Details: [logic/README.md](logic/README.md).

The fine-tuned 0.6B model's weights are not uploaded to GitHub (see [Reproduce the results](#reproduce-the-results)).

## RAG pilot: retrieved examples for the base 0.6B

A separate experiment: can the *base* Qwen3-0.6B, without fine-tuning, extract better if its prompt shows worked examples that look like the puzzle? With `USE_RAG` on, [rag.py](logic/pipeline/rag.py) loads the 915 training puzzles into an in-memory Chroma collection, which embeds each puzzle's text. For each test puzzle it finds the 3 most similar training puzzles and puts them in the extraction prompt, each as puzzle text plus its gold JSON. They replace the prompt's hand-written examples. Retrieval only ever searches the training set.

![RAG vs. no RAG](logic/data/plots/6_rag_vs_no_rag.png)

- **Accuracy:** 16.8% → 26.7% (17 → 27 of 101). Only RAG got 17 puzzles right and only no-RAG got 7 (exact McNemar p = 0.064): a strong trend, just short of significant.
- **Fewer contradictions:** extractions that Z3 found self-contradictory fell from 30 to 19.
- **Gains are mostly on single-type puzzles:** 6 → 13 of 27. Puzzles that mix two or three types barely moved (11 → 14 of 74).
- **Cost:** about 2.8× the input tokens (1,218 → 3,361) and 2× the time per puzzle (7.7 s → 15.4 s).
- **For scale:** the fine-tuned 0.6B in the main pipeline scores 91.1%.

**Why it seems to help.** A model this small mostly extracts by copying its examples. With the static prompt, the only example is a made-up Alice/Bob/Carol puzzle, and the base model sometimes copies it outright. In one [traced puzzle](logic/data/benchmark_runs_rag/rag_vs_norag_trace.md), it got every constraint right but reused the example's answer choices ("Bob is in slot 2") and left one person out, which crashed the Z3 step. With RAG, the examples are nearly the same puzzle with different names, so copying their structure gives nearly the right JSON. They also show each puzzle's text next to its JSON, so the model can see how each sentence becomes a constraint. This would also explain why single-type puzzles gain the most: they have close matches in the training set, and mixed puzzles have fewer.

**Caveat:** the test puzzles come from the same generator as the training puzzles, so a close match always exists. This shows RAG helps on puzzles like the training set. It doesn't yet show it helps on puzzles written in other words.

## More graphs

Accuracy vs. total model size:

![Accuracy vs. model size](logic/data/plots/2_accuracy_vs_params.png)

Cost per correct answer, as a multiple of the pipeline's:

![Cost per correct answer](logic/data/plots/3_cost_per_correct.png)

Output tokens per problem, thinking included:

![Output tokens per problem](logic/data/plots/4_output_tokens.png)

## Reproduce the results

> **The fine-tuned model is not on GitHub.** The `SFT_Extraction_Qwen3_0.6b-v4` weights (~610 MB) are excluded from this repo. A fresh clone can rerun the baselines and rebuild every graph and table from the saved results in [logic/data/benchmark_runs/](logic/data/benchmark_runs/). To rerun the pipeline itself, you first need to retrain the model with [NS_training.ipynb](logic/training/NS_training.ipynb) on Colab (its packages are listed in [training-requirements.txt](training-requirements.txt)), then import the GGUF file it writes into Ollama under the name the code expects: `ollama create SFT_Extraction_Qwen3_0.6b-v4 -f Modelfile`, with a Modelfile whose `FROM` line points at the GGUF.

Requires Python 3.12 and [Ollama](https://ollama.com) running locally: every model call goes through it. The baselines are Ollama Cloud models, so sign in with `ollama signin`. The pipeline's classifier needs `ollama pull qwen3:4b-q4_K_M`.

```
pip install -r requirements.txt
cd logic/pipeline
python run.py --baseline gpt-oss:120b-cloud --think high   # one run per baseline and thinking mode
python run.py --pipeline SFT-0.6b-v4                       # the pipeline
python ../plots/plot_results.py                            # graphs and tables -> logic/data/plots/
```

- For the pipeline run, first set `USE_GROUND_TRUTH_DOMAINS = False` in [run.py](logic/pipeline/run.py), so the classifier picks the domains. Other settings are also constants at the top. Each setup writes one file to [logic/data/benchmark_runs/](logic/data/benchmark_runs/). With `RESUME = True`, a stopped run picks up where it left off.
- For the RAG pilot, run `python run.py --pipeline qwen3:0.6b` with `USE_GROUND_TRUTH_DOMAINS = True`, once with `USE_RAG = False` and once with `True`. RAG runs write to [logic/data/benchmark_runs_rag/](logic/data/benchmark_runs_rag/). Then `python ../plots/plot_rag_results.py` draws graph 6.

## Repo layout

| Folder | Problem | Status |
|---|---|---|
| [logic/](logic/README.md) | Logic puzzles (ordering, knights and knaves, grouping) | The main project: fine-tuned extractor, Z3 solver, explanation engine, and the benchmark above |
| [math/](math/README.md) | Arithmetic word problems | The original prototype |
