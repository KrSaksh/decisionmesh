
import csv
import json
from pathlib import Path

from benchmarks.datasets import build_benchmark_dataset
from benchmarks.evaluation import Evaluator
from benchmarks.metrics import BenchmarkRecord, MetricsAggregator
from benchmarks.runners import (
    DecisionMeshBenchmarkRunner,
    StrongModelBaselineRunner,
)
from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models.llm import CheapModel, StrongModel
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter
from decisionmesh.tools import Calculator

RESULTS_DIR = Path("benchmarks/results")


def build_decisionmesh_runner() -> DecisionMeshBenchmarkRunner:
    feature_extractor = FeatureExtractor()

    decision_engine = DecisionEngine(
        router=DeterministicRouter(),
    )

    policy_engine = PolicyEngine(
        confidence_policy=ConfidencePolicy(threshold=0.75),
        fallback_policy=FallbackPolicy(),
    )

    executor = Executor(
        cheap_model=CheapModel(),
        strong_model=StrongModel(),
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


def build_baseline_runner() -> StrongModelBaselineRunner:
    return StrongModelBaselineRunner(
        strong_model=StrongModel(),
        evaluator=Evaluator(),
    )


def to_baseline_record(result) -> BenchmarkRecord:
    return BenchmarkRecord(
        task_id=result.task_id,
        success=result.execution.success,
        is_correct=result.evaluation.is_correct,
        latency_ms=result.execution.latency_ms,
        strategy="strong_model",
        estimated_cost=None,
        actual_cost=result.execution.actual_cost,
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
        category=result.category,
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
        "category",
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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = build_benchmark_dataset()

    aggregator = MetricsAggregator()

    baseline_runner = build_baseline_runner()
    decisionmesh_runner = build_decisionmesh_runner()

    baseline_records = []
    decisionmesh_records = []

    print(f"Running benchmark on {len(dataset)} cases...\n")

    for case in dataset:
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

    baseline_summary = aggregator.aggregate(baseline_records)
    decisionmesh_summary = aggregator.aggregate(decisionmesh_records)

    baseline_category_summary = aggregator.aggregate_by_category(
        baseline_records
    )

    decisionmesh_category_summary = aggregator.aggregate_by_category(
        decisionmesh_records
    )


    report = {
        "dataset_size": len(dataset),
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
    print(f"Known actual cost: {decisionmesh_summary.actual_cost_total_known}")
    print(f"Unknown actual costs: {decisionmesh_summary.actual_cost_unknown_count}")
    print(f"Strategy distribution: {decisionmesh_summary.strategy_distribution}")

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


if __name__ == "__main__":
    main()
