# One Platform RAG Chatbot (DSPy)

A Retrieval-Augmented Generation (RAG) chatbot built with [DSPy](https://dspy.ai/) and local [Ollama](https://ollama.com/) models to answer German and English questions about **One Platform** based strictly on a knowledge base. The project evaluates a baseline RAG pipeline, optimizes its prompts with `MIPROv2`, and evaluates the optimized model on a held-out test set.

## Project Structure

- `main.py` — CLI entry point for loading the dataset, configuring Ollama models, running baseline evaluation, optimizing with `MIPROv2`, and evaluating/saving the optimized chatbot.
- `onePlatformClasses.py` — DSPy signatures and modules:
  - `OnePlatformRAGSignature`: RAG signature returning `answerable`, `sources`, and `answer`.
  - `OnePlatformChatbot`: `dspy.Module` combining top-3 embedding retrieval (`dspy.retrievers.Embeddings`) with `dspy.ChainOfThought`.
  - `GradeAnswerPoints` / `judge`: LLM-as-a-judge predictor for scoring covered answer points and detecting response language.
- `vars.json` — Default values, descriptions, and allowed choices for CLI arguments.
- `one-platform-chatbot-dataset.json` — Knowledge base and benchmark dataset (14 documents and 50 German/English QA cases split into 30 train, 10 dev, and 10 test examples).
- `requirements.txt` — Python dependencies.
- `output/` — Generated evaluation results (`evaluator/baseline/`, `evaluator/test/`), saved optimized DSPy configs (`configs/`) and the running times (`timing/`) and tokens (`tokens/`) of all runs.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) running locally (default: `http://localhost:11434`) with the desired chat and embedding models pulled, e.g.:

```bash
ollama pull gemma3:12b
ollama pull nomic-embed-text
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run with default settings from `vars.json`:

```bash
python main.py
```

Run with custom options:

```bash
python main.py -m gemma3:27b -e nomic-embed-text -a medium --name_prefix exp1
```

### CLI Arguments

| Flag | Default | Choices / Notes | Description |
| --- | --- | --- | --- |
| `-m`, `--model` | `gemma3:12b` | `gemma3:12b`, `qwen3:12b`, `llama3:latest`, `gemma3:27b`, `gemma4:latest` | Ollama chat model for answering and judging |
| `-e`, `--embedder` | `nomic-embed-text` | `nomic-embed-text`, `nomic-embed-code` | Ollama embedding model for retrieval |
| `-a`, `--auto` | `light` | `light`, `medium`, `heavy` | `MIPROv2` optimization budget |
| `--api_base` | `http://localhost:11434` | URL | Base URL for the Ollama server |
| `--api_key` | `ollama` | String | API key passed to the endpoint |
| `--api_version` | `v1` | String | API path suffix used for the chat endpoint |
| `--name_prefix` | `None` | String | Optional prefix for saved output filenames |
| `--input_price` | `2.00` | US dollars | Price per million input tokens for the estimated cost |
| `--output_price` | `10.00` | US dollars | Price per million output tokens for the estimated cost |

## Evaluation & Optimization

1. **Baseline**: Evaluates the unoptimized `OnePlatformChatbot` on the `test` split and saves results to `output/evaluator/baseline/`.
2. **Optimization**: Compiles the chatbot using `dspy.MIPROv2` with the `train` and `dev` splits.
3. **Test & Save**: Evaluates the optimized chatbot on the `test` split (`output/evaluator/test/`) and saves the compiled configuration to `output/configs/`.

### Running Time

Every run measures how long its phases take and prints the times at the end. A completed run also adds a row to `output/timing/runs.csv` with its settings, the seconds per phase, and the scores before and after the optimization.

- **Setup**: connecting to the models and embedding the documents. DSPy caches embeddings on disk, so this is slower the first time a dataset is used.
- **Warm up**: one short request that makes Ollama load the chat model, so that the loading time does not count toward the baseline.
- **Baseline**, **Optimization** and **Test**: the three steps above.

Only compare runs where `use_cache` is off (the default), because cached answers take almost no time.

### Tokens

Every run also counts the tokens of the chat model and prints them at the end, split into input (what the model reads) and output (what it writes). A completed run saves them in two files:

- `output/tokens/tokens.csv`: one row per run with its settings, the tokens of each phase, the estimated cost and the largest request.
- `output/tokens/token_details.csv`: several rows per run that show what used the tokens in each phase. Both files have a `run` column to match them.

| Phase | Used by |
| --- | --- |
| Warm up | the warm-up request |
| Baseline and Test | the chatbot answering, the judge scoring |
| Optimization | `examples`: chatbot and judge while looking for good example answers |
| | `instructions`: the optimizer writing new instructions |
| | `trials`: chatbot and judge while trying out combinations |

- **Output/s**: output tokens divided by the time of the whole phase.
- **Cost**: what the tokens would cost with a paid model. Ollama itself is free. The default prices are those of GPT-6.1 Sol from December 2026.
- **Largest request**: a warning appears from 90% of the model's context length. Ollama silently leaves out examples that do not fit, which can lower the score. The size is an estimate, because Ollama only reports the shortened prompt.

Answers from the cache and the embedding model are not counted.

### Metric

Predictions are scored by `rag_metric`:

```text
score = (0.3 * source_score + 0.7 * point_score) * language_score * answerable_score
```

- `answerable_score`: `1.0` if predicted `answerable` matches ground truth, else `0.0`.
- `language_score`: `1.0` if detected answer language (`de`/`en`) matches the question's language, else `0.0`.
- `source_score`: Jaccard-style overlap of cited document IDs against `expected_sources`.
- `point_score`: Fraction of `expected_answer_points` covered according to `judge`.
