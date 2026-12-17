import argparse
import csv
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from benchmarks.day14_tasks import build_tasks
from benchmarks.model_calls import (
    BudgetedModelRunner,
    ModelCallBudget,
    balanced_sample,
)
from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models import Strategy, Task
from decisionmesh.models.llm import ModelRunner
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter
from decisionmesh.tools import Calculator
from scripts.model_factory import build_models

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(
    os.environ.get("DECISIONMESH_RESULTS_DIR", str(ROOT / "benchmarks" / "results"))
)
OUTPUT_FILE = OUTPUT_DIR / "day14_results.csv"


def build_runner(
    cheap_model: ModelRunner | None = None,
    strong_model: ModelRunner | None = None,
) -> IntegrationRunner:
    if cheap_model is None and strong_model is None:
        cheap_model, strong_model = build_models()
    elif cheap_model is None or strong_model is None:
        raise ValueError("Provide both cheap_model and strong_model, or neither.")

    return IntegrationRunner(
        feature_extractor=FeatureExtractor(),
        decision_engine=DecisionEngine(DeterministicRouter()),
        policy_engine=PolicyEngine(
            confidence_policy=ConfidencePolicy(threshold=0.75),
            fallback_policy=FallbackPolicy(),
        ),
        executor=Executor(
            cheap_model=cheap_model,
            strong_model=strong_model,
            calculator=Calculator(),
        ),
    )


def write_results(results) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "task_id",
        "task_type",
        "input",
        "input_length",
        "word_count",
        "has_math_expression",
        "is_calculable_expression",
        "has_code_indicators",
        "estimated_complexity",
        "initial_strategy",
        "final_strategy",
        "confidence",
        "success",
        "output",
        "latency_ms",
        "estimated_cost",
        "actual_cost",
        "usage_estimated_cost",
        "cost_source",
        "input_tokens",
        "output_tokens",
        "error",
        "attempt_count",
        "fallback_reason",
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    "task_id": result.task_id,
                    "task_type": result.task_type.value,
                    "input": result.input,
                    "input_length": result.features.input_length,
                    "word_count": result.features.word_count,
                    "has_math_expression": (
                        result.features.has_math_expression
                    ),
                    "is_calculable_expression": result.features.is_calculable_expression,
                    "has_code_indicators": (
                        result.features.has_code_indicators
                    ),
                    "estimated_complexity": (
                        result.features.estimated_complexity
                    ),
                    "initial_strategy": result.initial_strategy.value,
                    "final_strategy": result.final_strategy.value,
                    "confidence": result.confidence,
                    "success": result.success,
                    "output": result.output,
                    "latency_ms": result.latency_ms,
                    "estimated_cost": result.estimated_cost,
                    "actual_cost": result.actual_cost,
                    "usage_estimated_cost": result.usage_estimated_cost,
                    "cost_source": result.cost_source,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "error": result.error,
                    "attempt_count": result.attempt_count,
                    "fallback_reason": result.fallback_reason,
                }
            )


def print_report(results) -> None:
    total = len(results)
    successful = sum(result.success for result in results)
    failed = total - successful

    initial_counts = Counter(
        result.initial_strategy.value for result in results
    )
    final_counts = Counter(
        result.final_strategy.value for result in results
    )
    fallbacks = sum(
        result.fallback_reason is not None
        for result in results
    )
    total_attempts = sum(result.attempt_count for result in results)

    average_latency = (
        sum(result.latency_ms for result in results) / total
        if total
        else 0.0
    )
    estimated_cost = sum(result.estimated_cost for result in results)
    priced_usage_costs = [
        result.usage_estimated_cost
        for result in results
        if result.usage_estimated_cost is not None
    ]
    input_token_counts = [
        result.input_tokens for result in results if result.input_tokens is not None
    ]
    output_token_counts = [
        result.output_tokens for result in results if result.output_tokens is not None
    ]

    known_costs = [
        result.actual_cost
        for result in results
        if result.actual_cost is not None
    ]

    actual_cost = sum(known_costs)
    unknown_cost_count = sum(
        result.actual_cost is None
        for result in results
    )

    print("\nDecisionMesh Day 14 Integration Run")
    print("=" * 40)
    print(f"Tasks:              {total}")
    print(f"Successful:         {successful}")
    print(f"Failed:             {failed}")
    print(
        f"Success rate:       {successful / total:.1%}"
        if total
        else "Success rate:       N/A"
    )
    print(f"Fallbacks:          {fallbacks}")
    print(f"Execution attempts: {total_attempts}")
    print(f"Average latency:    {average_latency:.4f} ms")
    print(f"Estimated cost:     {estimated_cost:.4f}")
    print("  (illustrative cost units, not provider prices)")
    print(
        "Usage cost estimate: "
        f"{sum(priced_usage_costs):.6f} ({len(priced_usage_costs)} tasks priced)"
    )
    print(
        "Reported tokens:    "
        f"{sum(input_token_counts)} input / {sum(output_token_counts)} output"
    )
    print(
        f"Known actual cost:  {actual_cost:.4f}"
        f" ({len(known_costs)} executions)"
    )
    print(f"Unknown costs:      {unknown_cost_count}")

    print("\nInitial strategies:")
    for strategy in sorted(initial_counts):
        print(f"  {strategy:<18} {initial_counts[strategy]}")

    print("\nFinal strategies:")
    for strategy in sorted(final_counts):
        print(f"  {strategy:<18} {final_counts[strategy]}")

    if failed:
        print("\nFailed tasks:")
        for result in results:
            if not result.success:
                print(f"  {result.task_id}: {result.error}")

    print(f"\nCSV report: {OUTPUT_FILE}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Day 14 integration suite.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Run a balanced sample of at most N tasks across task groups.",
    )
    parser.add_argument(
        "--max-model-calls",
        type=int,
        help="Hard ceiling on model request attempts during this run.",
    )
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.max_model_calls is not None and args.max_model_calls < 1:
        parser.error("--max-model-calls must be at least 1.")
    provider = os.environ.get("DECISIONMESH_PROVIDER", "mock").strip().lower()
    if provider == "openai" and args.max_model_calls is None:
        parser.error(
            "--max-model-calls is required when DECISIONMESH_PROVIDER=openai."
        )
    return args


def max_model_calls_for_task(runner: IntegrationRunner, task: Task) -> int:
    features = runner.feature_extractor.extract(task)
    decision = runner.decision_engine.decide(task, features)
    selected = runner.policy_engine.apply(decision)

    if selected.strategy == Strategy.CHEAP_MODEL:
        return 2  # Initial request plus one possible strong-model retry.
    if selected.strategy == Strategy.STRONG_MODEL:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    full_tasks = build_tasks()

    if not full_tasks:
        raise RuntimeError("The integration dataset is empty.")

    tasks = balanced_sample(
        full_tasks,
        args.limit,
        group_key=lambda task: task.id.split("-", maxsplit=1)[0],
    )
    cheap_adapter, strong_adapter = build_models()
    call_budget = ModelCallBudget(args.max_model_calls)
    cheap_model = BudgetedModelRunner(cheap_adapter, call_budget)
    strong_model = BudgetedModelRunner(strong_adapter, call_budget)
    runner = build_runner(cheap_model, strong_model)

    results = []
    stop_reason = "completed"
    for task in tasks:
        worst_case_calls = max_model_calls_for_task(runner, task)
        if not call_budget.can_reserve(worst_case_calls):
            stop_reason = "model_call_limit_before_next_complete_task"
            print(
                "Stopping before the next task because the remaining model-call "
                "budget cannot cover its route and possible retry."
            )
            break
        results.append(runner.run(task))

    if stop_reason == "completed" and len(tasks) < len(full_tasks):
        stop_reason = "task_limit_reached"

    write_results(results)
    print_report(results)
    print(
        f"Tasks selected/completed: {len(tasks)}/{len(results)} "
        f"(available: {len(full_tasks)})"
    )
    print(
        f"Model calls used/cap: {call_budget.calls_made}/"
        f"{call_budget.limit if call_budget.limit is not None else 'unlimited'}"
    )
    print(f"Stop reason: {stop_reason}")


if __name__ == "__main__":
    main()
