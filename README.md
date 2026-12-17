# DecisionMesh

> **Cost-aware decision infrastructure for autonomous AI agents.**

[![Status](https://img.shields.io/badge/status-runnable%20prototype-blue.svg)](#current-status)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

DecisionMesh is a runnable prototype for selecting an execution strategy for AI tasks. It routes supported arithmetic to a deterministic calculator and other tasks to cheap or strong model adapters using deterministic task features.

Instead of sending every task to an expensive reasoning model, DecisionMesh evaluates incoming requests and routes them between lightweight models, stronger models, and deterministic tools. Human review routing is not implemented yet.

---

## Idea

```text
                          Task
                           |
                           v
                   +----------------+
                   |  DecisionMesh  |
                   | Decision Layer |
                   +-------+--------+
                           |
               +-----------+-----------+
               |           |           |
               v           v           v
           Cheap LLM   Strong LLM    Tool
```

---

## Goals

* **Reduce Costs:** Minimize unnecessary calls to high-cost reasoning models.
* **Maintain Performance:** Preserve high task-success rates across diverse agent workflows.
* **Traceability & Metrics:** Measure latency and inference cost in real time.
* **Smart Routing:** Provide confidence-aware routing and automated fallback mechanisms.
* **Policy Enforcement:** Support deterministic rule enforcement and safety constraints.
* **Benchmarking:** Measure dynamic routing efficiency against fixed-model baselines.

---

## Current Status

**Runnable routing and benchmark prototype**

The repository includes feature extraction, deterministic routing, confidence and fallback policies, safe arithmetic execution, mock model adapters, an optional OpenAI Responses API adapter, and a 100-case benchmark with JSON and CSV reporting. Mock adapters remain the default. Real model quality and latency require running the benchmark against real provider models; reported token counts come from provider usage fields.

---

## Architecture

Implemented in this prototype:

- Task and feature models
- Feature-driven deterministic routing
- Mock and optional OpenAI Responses API model adapters behind a model runner interface
- Safe arithmetic calculator
- Route-confidence policy and one bounded retry from a failed cheap-model call
- Benchmark evaluation with cost-known and cost-unknown accounting
- Per-category metrics and JSON/CSV reports

FastAPI, PostgreSQL, other provider adapters, production observability, load testing, and deployment are future work.

The current routing rules are intentionally simple and inspectable:

| Signal | Route |
| --- | --- |
| Standalone arithmetic or a direct calculation request | Calculator tool |
| Math reasoning, code task, code syntax, or a non-direct embedded expression | Strong model |
| Classification or extraction with estimated complexity below `0.7` | Cheap model |
| Other task with estimated complexity below `0.4` | Cheap model |
| Remaining tasks | Strong model |

## Run the project

Use Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
ruff check .
python -m scripts.run_benchmark
python -m scripts.run_day14
```

The benchmark writes reports under `benchmarks/results/`. Set `DECISIONMESH_RESULTS_DIR=/tmp/decisionmesh-results` to write reports elsewhere. Its configured cost units are illustrative assumptions (tool `0.0`, cheap model `0.001`, strong model `0.01`), not measured provider prices. The strong-model-only baseline uses the same `0.01` per-call estimate so the report can compare routing decisions under a common assumption.

### Optional OpenAI inference

The project defaults to deterministic mocks and makes no network requests. To opt into real inference, set `DECISIONMESH_PROVIDER=openai`, `OPENAI_API_KEY`, and explicit model IDs in `DECISIONMESH_CHEAP_MODEL` and `DECISIONMESH_STRONG_MODEL`. Both benchmark scripts require `--max-model-calls` in OpenAI mode, and accept `--limit` for a balanced small sample. Requests may incur charges. The adapter uses the [Responses API](https://developers.openai.com/api/docs/guides/text). To include a separate usage-based cost estimate, set both input and output prices per million tokens for each model tier. Cached input pricing is optional. The API-reported token counts and configured rates produce an estimate, not the provider's billed amount. Leave rates unset to capture tokens without estimating cost. Rates change, so check the [provider pricing page](https://developers.openai.com/api/docs/pricing) before configuring them.

Example shell setup (replace model IDs and rates with current values for your account):

```bash
export DECISIONMESH_PROVIDER=openai
export OPENAI_API_KEY="..."
export DECISIONMESH_CHEAP_MODEL="..."
export DECISIONMESH_STRONG_MODEL="..."
export DECISIONMESH_CHEAP_INPUT_PRICE_PER_MILLION="..."
export DECISIONMESH_CHEAP_OUTPUT_PRICE_PER_MILLION="..."
export DECISIONMESH_STRONG_INPUT_PRICE_PER_MILLION="..."
export DECISIONMESH_STRONG_OUTPUT_PRICE_PER_MILLION="..."
python -m scripts.run_benchmark --limit 5 --max-model-calls 15
```

The sample is selected round-robin across categories. The call limit is a hard ceiling on model request attempts, shared across the strong-model baseline, DecisionMesh, and retries. Before starting each task, the runner reserves enough calls for its baseline, initial route, and possible retry; if the remaining cap is too small, it stops before that task. This is a request-count limit, not a dollar spend cap. The report records the selected/completed case counts, categories, calls used, limit, and stop reason. The Day 14 runner accepts the same options.

Benchmark JSON and CSV include provider-reported token totals, a distinct usage-based cost estimate when rates are configured, and the existing illustrative router estimates. Actual invoice costs remain unknown.

Route confidence is a heuristic for choosing a route. It is not a calibrated prediction of answer correctness. The built-in router's fixed confidence values (0.80, 0.85, and 0.99) all clear the default 0.75 threshold, so the confidence fallback is primarily an extension point today; the active automatic fallback is the one retry after a failed cheap-model execution. The mock adapters return placeholder text, so use arithmetic tool results to check deterministic execution and run an explicitly configured provider benchmark before making model quality claims.

---

## Research Question

> **Can a low-latency decision layer reduce AI inference cost and latency while maintaining task success compared with using a single large model for every task?**

---

## License

This project is licensed under the [MIT License](LICENSE).
