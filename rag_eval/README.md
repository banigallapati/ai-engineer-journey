# RAG Evaluation

Evaluate a RAG (Retrieval Augmented Generation) system with custom metrics

## Quick Start

### 1. Set Your API Key

Both the RAG app (`rag.py`) and the evaluation grader (`evals.py`) use Anthropic Claude (`claude-opus-5-5`):

```bash
export ANTHROPIC_API_KEY="your-anthropic-key"
```

### 2. Install Dependencies

Using `uv` (recommended):

```bash
uv sync
```

Or using `pip`:

```bash
pip install -e .
```

### 3. Run the Evaluation

Using `uv`:

```bash
uv run python evals.py
```

Or using `pip`:

```bash
python evals.py
```

## Project Structure

```
rag_eval/
├── README.md           # This file
├── pyproject.toml      # Project configuration
├── rag.py              # Your RAG application code
├── evals.py            # Evaluation workflow
├── __init__.py         # Makes this a Python package
└── evals/              # Evaluation-related data
    ├── datasets/       # Test datasets
    ├── experiments/    # Experiment results
    └── logs/           # Evaluation logs and traces
```

## Customization

### Change the Model

The RAG app's model is set by the `MODEL` constant at the top of `rag.py`.

The grader's model is set in `evals.py`:

```python
from anthropic import Anthropic
from ragas.llms import llm_factory

llm = llm_factory("claude-opus-5-5", provider="anthropic", client=Anthropic(), max_tokens=4096)
```

`claude-opus-5-5` always thinks before it answers, and that thinking counts toward `max_tokens`, so keep it well above Ragas's 1024-token default.

To grade with a different provider, pass that provider's client to `llm_factory`. See the [Ragas LLM docs](https://docs.ragas.io) for the providers it supports.

### Customize Test Cases

Edit the `load_dataset()` function in `evals.py` to add or modify test cases.

### Change Evaluation Metrics

Update the `my_metric` definition in `evals.py` to use different grading criteria.

## Documentation

Visit https://docs.ragas.io for more information.
