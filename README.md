# LLM Evaluation & Observability

![CI](https://github.com/MyGitmyth/llm-eval-observability/actions/workflows/ci.yml/badge.svg)

A reproducible evaluation harness for evidence-grounded question answering. Compare deterministic baselines or opt into a local Ollama model, record per-case traces, measure citation validity and answerability, and prevent metric regressions.

```mermaid
flowchart LR
  D[Versioned dataset] --> A[Adapter]
  A --> R[Answer + citations]
  R --> V[Expected fragment / exact quote checks]
  V --> T[Per-case trace + latency]
  T --> M[Aggregated metrics]
  M --> G[Regression gate]
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
llm-eval-observability evaluate evaluation/questions.json --adapter first --out baseline.json
llm-eval-observability evaluate evaluation/questions.json --adapter lexical --out candidate.json
llm-eval-observability gate baseline.json candidate.json
```

To benchmark a local LLM after pulling qwen3:4b in Ollama:

```bash
llm-eval-observability evaluate evaluation/questions.json --adapter ollama --model qwen3:4b --out model.json
```

## Metrics

Ten synthetic cases (six answerable and four unanswerable) compare deterministic adapters:

| Metric | First evidence | Lexical evidence |
|---|---:|---:|
| Correct outcomes | 4/10 | 8/10 |
| Expected quote success | 3/6 | 5/6 |
| Negative abstention | 1/4 | 3/4 |
| Exact citation validity | 100% | 100% |

Exact quote validity is not semantic entailment; both adapters can quote irrelevant evidence. The lexical adapter improves this small example but still incorrectly answers one unanswerable case.

## Observability and reliability

- Dataset fingerprint prevents invalid cross-dataset regression comparisons.
- Per-case traces record answer, source, quote, optional model token count, latency and exception category.
- Aggregates include p50/p95 latency, citation validity, answer correctness, abstention and errors.
- Regression gate rejects accuracy, quote, abstention or citation validity drops beyond a configured threshold, or increased errors.
- Model errors never count as correct abstentions.

```bash
python -m unittest discover -s tests -v
python evaluation/run.py
```

## Limitations

The offline adapters are deterministic, not LLMs. The optional live Ollama path is not benchmarked here. The small, authored synthetic set does not establish general model accuracy; exact-fragment and citation checks do not establish factuality, completeness or semantic grounding. No production tracing backend, hosted dashboard or cost measurements are claimed. Trace content may contain private corpus text; use synthetic data or approved controls. See [design notes](docs/design.md).
