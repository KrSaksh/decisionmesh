
import argparse
import csv
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from benchmarks.datasets import build_benchmark_dataset
from benchmarks.evaluation import Evaluator
from benchmarks.metrics import BenchmarkRecord, MetricsAggregator
from benchmarks.model_calls import (
    BudgetedModelRunner,
    ModelCallBudget,
    balanced_sample,
)
from benchmarks.runners import (
    DecisionMeshBenchmarkRunner,
    StrongModelBaselineRunner,
)
from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models import (
    CHEAP_MODEL_ESTIMATED_COST,
    STRONG_MODEL_ESTIMATED_COST,
    TOOL_ESTIMATED_COST,
    Strategy,
)
from decisionmesh.models.llm import ModelRunner
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter
from decisionmesh.tools import Calculator
from scripts.model_factory import build_models

RESULTS_DIR = Path(
    os.environ.get("DECISIONMESH_RESULTS_DIR", "benchmarks/results")
)


def build_decisionmesh_runner(
    cheap_model: ModelRunner | None = None,
    strong_model: ModelRunner | None = None,
) -> DecisionMeshBenchmarkRunner:
    if cheap_model is None and strong_model is None:
        cheap_model, strong_model = build_models()
    elif cheap_model is None or strong_model is None:
        raise ValueError("Provide both cheap_model and strong_model, or neither.")

    feature_extractor = FeatureExtractor()

    decision_engine = DecisionEngine(
        router=DeterministicRouter(),
    )

    policy_engine = PolicyEngine(
        confidence_policy=ConfidencePolicy(threshold=0.75),
        fallback_policy=FallbackPolicy(),
    )

    executor = Executor(
        cheap_model=cheap_model,
        strong_model=strong_model,
        calculator=Calculator(),
    )

    integration_runner = IntegrationRunner(
        feature_extractor=feature_extractor,
        decision_engine=decision_engine,
        policy_engine=policy_engine,
        executor=executor,
    )

    return DecisionMeshBenchmarkRunner(
        integration_runner=integration_runner,
        evaluator=Evaluator(),
    )


def build_baseline_runner(
    strong_model: ModelRunner | None = None,
) -> StrongModelBaselineRunner:
    if strong_model is None:
        _, strong_model = build_models()
    return StrongModelBaselineRunner(
        strong_model=strong_model,
        evaluator=Evaluator(),
    )


def to_baseline_record(result) -> BenchmarkRecord:
    return BenchmarkRecord(
        task_id=result.task_id,
        success=result.execution.success,
        is_correct=result.evaluation.is_correct,
        latency_ms=result.execution.latency_ms,
        strategy="strong_model",
        estimated_cost=STRONG_MODEL_ESTIMATED_COST,
        actual_cost=result.execution.actual_cost,
        usage_estimated_cost=result.execution.usage_estimated_cost,
        input_tokens=result.execution.input_tokens,
        output_tokens=result.execution.output_tokens,
        category=result.category,
    )


def to_decisionmesh_record(result) -> BenchmarkRecord:
    integration = result.integration_result

    strategy = (
        integration.final_strategy.value
        if hasattr(integration.final_strategy, "value")
        else str(integration.final_strategy)
    )

    return BenchmarkRecord(
        task_id=result.task_id,
        success=integration.success,
        is_correct=result.evaluation.is_correct,
        latency_ms=integration.latency_ms,
        strategy=strategy,
        estimated_cost=integration.estimated_cost,
        actual_cost=integration.actual_cost,
        usage_estimated_cost=integration.usage_estimated_cost,
        input_tokens=integration.input_tokens,
        output_tokens=integration.output_tokens,
        category=result.category,
        attempt_count=integration.attempt_count,
        fallback_used=integration.fallback_reason is not None,
    )


def write_csv(
    baseline_records: list[BenchmarkRecord],
    decisionmesh_records: list[BenchmarkRecord],
) -> None:
    output_path = RESULTS_DIR / "benchmark_results.csv"

    fieldnames = [
        "system",
        "task_id",
        "success",
        "is_correct",
        "latency_ms",
        "strategy",
        "estimated_cost",
        "actual_cost",
        "usage_estimated_cost",
        "input_tokens",
        "output_tokens",
        "category",
        "attempt_count",
        "fallback_used",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for system, records in [
            ("strong_model_baseline", baseline_records),
            ("decisionmesh", decisionmesh_records),
        ]:
            for record in records:
                writer.writerow({
                    "system": system,
                    **record.model_dump(),
                })

    print(f"CSV report written to: {output_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DecisionMesh benchmark.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Run a balanced sample of at most N tasks across benchmark categories.",
    )
    parser.add_argument(
        "--max-model-calls",
        type=int,
        help="Hard ceiling on model request attempts across both benchmark systems.",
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


def max_model_calls_for_case(
    case,
    runner: DecisionMeshBenchmarkRunner,
) -> int:
    """Reserve enough budget for baseline, route, and a possible cheap retry."""
    integration_runner = runner.integration_runner
    features = integration_runner.feature_extractor.extract(case.task)
    decision = integration_runner.decision_engine.decide(case.task, features)
    selected = integration_runner.policy_engine.apply(decision)

    decisionmesh_calls = 0
    if selected.strategy == Strategy.CHEAP_MODEL:
        decisionmesh_calls = 2
    elif selected.strategy == Strategy.STRONG_MODEL:
        decisionmesh_calls = 1
    return 1 + decisionmesh_calls


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    full_dataset = build_benchmark_dataset()
    dataset = balanced_sample(
        full_dataset,
        args.limit,
        group_key=lambda case: case.category,
    )

    cheap_adapter, strong_adapter = build_models()
    call_budget = ModelCallBudget(args.max_model_calls)
    cheap_model = BudgetedModelRunner(cheap_adapter, call_budget)
    strong_model = BudgetedModelRunner(strong_adapter, call_budget)

    aggregator = MetricsAggregator()

    baseline_runner = build_baseline_runner(strong_model)
    decisionmesh_runner = build_decisionmesh_runner(cheap_model, strong_model)

    baseline_records = []
    decisionmesh_records = []

    print(
        f"Running {len(dataset)} of {len(full_dataset)} benchmark cases; "
        f"model-call cap: {args.max_model_calls or 'none'}...\n"
    )

    stop_reason = "completed"

    for case in dataset:
        worst_case_calls = max_model_calls_for_case(case, decisionmesh_runner)
        if not call_budget.can_reserve(worst_case_calls):
            stop_reason = "model_call_limit_before_next_complete_case"
            print(
                "Stopping before the next task because the remaining model-call "
                "budget cannot cover its baseline, route, and possible retry."
            )
            break

        baseline_result = baseline_runner.run(case)
        decisionmesh_result = decisionmesh_runner.run(case)

        baseline_records.append(
            to_baseline_record(baseline_result)
        )

        decisionmesh_records.append(
            to_decisionmesh_record(decisionmesh_result)
        )

        print(
            f"{case.task.id}: "
            f"Baseline correct={baseline_result.evaluation.is_correct}, "
            f"DecisionMesh correct={decisionmesh_result.evaluation.is_correct}"
        )

    if stop_reason == "completed" and len(dataset) < len(full_dataset):
        stop_reason = "task_limit_reached"

    baseline_summary = aggregator.aggregate(baseline_records)
    decisionmesh_summary = aggregator.aggregate(decisionmesh_records)

    baseline_category_summary = aggregator.aggregate_by_category(
        baseline_records
    )

    decisionmesh_category_summary = aggregator.aggregate_by_category(
        decisionmesh_records
    )


    report = {
        "dataset_size": len(full_dataset),
        "cases_selected": len(dataset),
        "cases_completed": len(baseline_records),
        "categories_selected": dict(
            Counter(case.category for case in dataset)
        ),
        "categories_completed": dict(
            Counter(record.category for record in baseline_records)
        ),
        "model_calls": {
            "used": call_budget.calls_made,
            "limit": call_budget.limit,
            "stop_reason": stop_reason,
        },
        "cost_assumptions": {
            "tool": TOOL_ESTIMATED_COST,
            "cheap_model": CHEAP_MODEL_ESTIMATED_COST,
            "strong_model": STRONG_MODEL_ESTIMATED_COST,
            "note": "Illustrative cost units; provider charges are not measured.",
        },
        "usage_cost_basis": (
            "Optional estimate from provider-reported token usage and configured "
            "per-million token prices; not an invoice amount."
        ),
        "baseline": baseline_summary.model_dump(),
        "decisionmesh": decisionmesh_summary.model_dump(),
        "baseline_by_category": {
            category: summary.model_dump()
            for category, summary in baseline_category_summary.items()
        },
        "decisionmesh_by_category": {
            category: summary.model_dump()
            for category, summary in decisionmesh_category_summary.items()
        },
        "comparison": {
            "accuracy_difference": (
                decisionmesh_summary.accuracy - baseline_summary.accuracy
            ),
            "execution_success_rate_difference": (
                decisionmesh_summary.execution_success_rate
                - baseline_summary.execution_success_rate
            ),
            "estimated_cost_difference": (
                decisionmesh_summary.estimated_cost_total
                - baseline_summary.estimated_cost_total
            ),
            "estimated_cost_reduction_ratio": (
                (baseline_summary.estimated_cost_total
                 - decisionmesh_summary.estimated_cost_total)
                / baseline_summary.estimated_cost_total
                if baseline_summary.estimated_cost_total > 0
                else None
            ),
        },
    }


    json_path = RESULTS_DIR / "benchmark_report.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    write_csv(baseline_records, decisionmesh_records)

    print("\n========== BENCHMARK SUMMARY ==========")

    print("\nStrong Model Baseline")
    print(f"Accuracy: {baseline_summary.accuracy:.2%}")
    print(
        "Execution success rate: "
        f"{baseline_summary.execution_success_rate:.2%}"
    )
    print(f"Average latency: {baseline_summary.average_latency_ms:.4f} ms")
    print(f"Estimated cost: {baseline_summary.estimated_cost_total}")
    print(
        "Usage-based cost estimate: "
        f"{baseline_summary.usage_estimated_cost_total} "
        f"({baseline_summary.usage_estimated_cost_known_count} tasks priced)"
    )
    print(
        "Reported tokens (input/output): "
        f"{baseline_summary.input_tokens_total_known}/"
        f"{baseline_summary.output_tokens_total_known}"
    )
    print(f"Known actual cost: {baseline_summary.actual_cost_total_known}")
    print(f"Unknown actual costs: {baseline_summary.actual_cost_unknown_count}")

    print("\nDecisionMesh")
    print(f"Accuracy: {decisionmesh_summary.accuracy:.2%}")
    print(
        "Execution success rate: "
        f"{decisionmesh_summary.execution_success_rate:.2%}"
    )
    print(f"Average latency: {decisionmesh_summary.average_latency_ms:.4f} ms")
    print(f"Estimated cost: {decisionmesh_summary.estimated_cost_total}")
    print(
        "Usage-based cost estimate: "
        f"{decisionmesh_summary.usage_estimated_cost_total} "
        f"({decisionmesh_summary.usage_estimated_cost_known_count} tasks priced)"
    )
    print(
        "Reported tokens (input/output): "
        f"{decisionmesh_summary.input_tokens_total_known}/"
        f"{decisionmesh_summary.output_tokens_total_known}"
    )
    if baseline_summary.estimated_cost_total > 0:
        reduction = (
            baseline_summary.estimated_cost_total
            - decisionmesh_summary.estimated_cost_total
        ) / baseline_summary.estimated_cost_total
        print(
            "Estimated cost reduction vs strong-model-only "
            f"under configured assumptions: {reduction:.2%}"
        )
    print("Estimated costs use illustrative units, not provider prices.")
    print(f"Known actual cost: {decisionmesh_summary.actual_cost_total_known}")
    print(f"Unknown actual costs: {decisionmesh_summary.actual_cost_unknown_count}")
    print(f"Strategy distribution: {decisionmesh_summary.strategy_distribution}")
    print(
        f"Execution attempts: {decisionmesh_summary.total_attempts} "
        f"({decisionmesh_summary.extra_attempts} retries; "
        f"{decisionmesh_summary.fallback_tasks} fallback tasks)"
    )

    print("\n========== CATEGORY-LEVEL ACCURACY ==========")

    print(
        f"{'Category':<22}"
        f"{'Baseline':>14}"
        f"{'DecisionMesh':>16}"
    )

    for category in sorted(decisionmesh_category_summary):
        baseline_accuracy = baseline_category_summary[category].accuracy
        decisionmesh_accuracy = decisionmesh_category_summary[category].accuracy

        print(
            f"{category:<22}"
            f"{baseline_accuracy:>13.2%}"
            f"{decisionmesh_accuracy:>15.2%}"
        )

    print("\nReports generated successfully.")
    print(
        f"Cases completed: {len(baseline_records)}/{len(dataset)} selected "
        f"({len(full_dataset)} available)"
    )
    print(
        f"Model calls used/cap: {call_budget.calls_made}/"
        f"{call_budget.limit if call_budget.limit is not None else 'unlimited'}; "
        f"stop reason: {stop_reason}"
    )


if __name__ == "__main__":
    main()
