
import pytest

from benchmarks.metrics import (
    BenchmarkRecord,
    MetricsAggregator,
)


@pytest.fixture
def aggregator():
    return MetricsAggregator()


def test_aggregates_accuracy_and_execution_success(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="tool",
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=False,
            latency_ms=20.0,
            strategy="strong_model",
        ),
        BenchmarkRecord(
            task_id="task-3",
            success=False,
            is_correct=False,
            latency_ms=30.0,
            strategy="cheap_model",
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.total_tasks == 3
    assert summary.correct_tasks == 1
    assert summary.accuracy == pytest.approx(1 / 3)
    assert summary.successful_executions == 2
    assert summary.execution_success_rate == pytest.approx(2 / 3)


def test_calculates_latency_metrics(aggregator):
    records = [
        BenchmarkRecord(
            task_id=f"task-{i}",
            success=True,
            is_correct=True,
            latency_ms=float(latency),
            strategy="strong_model",
        )
        for i, latency in enumerate([10, 20, 30, 40, 50])
    ]

    summary = aggregator.aggregate(records)

    assert summary.average_latency_ms == pytest.approx(30.0)
    assert summary.p50_latency_ms == pytest.approx(30.0)
    assert summary.p95_latency_ms == pytest.approx(48.0)
    assert summary.p99_latency_ms == pytest.approx(49.6)


def test_tracks_known_and_unknown_actual_costs(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="tool",
            actual_cost=0.0,
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=True,
            latency_ms=20.0,
            strategy="strong_model",
            actual_cost=0.25,
        ),
        BenchmarkRecord(
            task_id="task-3",
            success=True,
            is_correct=False,
            latency_ms=30.0,
            strategy="cheap_model",
            actual_cost=None,
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.actual_cost_total_known == pytest.approx(0.25)
    assert summary.actual_cost_known_count == 2
    assert summary.actual_cost_unknown_count == 1


def test_tracks_estimated_costs(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="tool",
            estimated_cost=0.0,
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=True,
            latency_ms=20.0,
            strategy="strong_model",
            estimated_cost=0.15,
        ),
        BenchmarkRecord(
            task_id="task-3",
            success=True,
            is_correct=True,
            latency_ms=30.0,
            strategy="cheap_model",
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.estimated_cost_total == pytest.approx(0.15)
    assert summary.estimated_cost_known_count == 2


def test_tracks_provider_usage_separately_from_router_and_actual_cost(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="cheap_model",
            estimated_cost=0.001,
            usage_estimated_cost=0.0004,
            input_tokens=25,
            output_tokens=10,
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=False,
            latency_ms=20.0,
            strategy="strong_model",
            input_tokens=100,
            output_tokens=30,
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.estimated_cost_total == pytest.approx(0.001)
    assert summary.usage_estimated_cost_total == pytest.approx(0.0004)
    assert summary.usage_estimated_cost_known_count == 1
    assert summary.input_tokens_total_known == 125
    assert summary.input_tokens_known_count == 2
    assert summary.output_tokens_total_known == 40
    assert summary.output_tokens_known_count == 2
    assert summary.actual_cost_known_count == 0
    assert summary.actual_cost_unknown_count == 2


def test_tracks_strategy_distribution(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="tool",
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=True,
            latency_ms=20.0,
            strategy="strong_model",
        ),
        BenchmarkRecord(
            task_id="task-3",
            success=True,
            is_correct=True,
            latency_ms=30.0,
            strategy="tool",
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.strategy_distribution == {
        "tool": 2,
        "strong_model": 1,
    }


def test_tracks_attempts_and_fallbacks(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="strong_model",
            attempt_count=2,
            fallback_used=True,
        ),
        BenchmarkRecord(
            task_id="task-2",
            success=True,
            is_correct=True,
            latency_ms=20.0,
            strategy="tool",
        ),
    ]

    summary = aggregator.aggregate(records)

    assert summary.total_attempts == 3
    assert summary.extra_attempts == 1
    assert summary.fallback_tasks == 1


def test_empty_dataset_returns_zero_metrics(aggregator):
    summary = aggregator.aggregate([])

    assert summary.total_tasks == 0
    assert summary.accuracy == 0.0
    assert summary.average_latency_ms is None
    assert summary.p95_latency_ms is None
    assert summary.actual_cost_unknown_count == 0
    assert summary.strategy_distribution == {}
    assert summary.total_attempts == 0
    assert summary.extra_attempts == 0
    assert summary.fallback_tasks == 0


def test_zero_actual_cost_is_not_treated_as_unknown(aggregator):
    records = [
        BenchmarkRecord(
            task_id="task-1",
            success=True,
            is_correct=True,
            latency_ms=1.0,
            strategy="tool",
            actual_cost=0.0,
        )
    ]

    summary = aggregator.aggregate(records)

    assert summary.actual_cost_total_known == 0.0
    assert summary.actual_cost_known_count == 1
    assert summary.actual_cost_unknown_count == 0


def test_aggregates_metrics_by_category(aggregator):
    records = [
        BenchmarkRecord(
            task_id="math-1",
            category="arithmetic",
            success=True,
            is_correct=True,
            latency_ms=10.0,
            strategy="tool",
        ),
        BenchmarkRecord(
            task_id="math-2",
            category="arithmetic",
            success=True,
            is_correct=True,
            latency_ms=20.0,
            strategy="tool",
        ),
        BenchmarkRecord(
            task_id="code-1",
            category="code_understanding",
            success=True,
            is_correct=False,
            latency_ms=30.0,
            strategy="strong_model",
        ),
    ]

    summaries = aggregator.aggregate_by_category(records)

    assert summaries["arithmetic"].total_tasks == 2
    assert summaries["arithmetic"].accuracy == 1.0

    assert summaries["code_understanding"].total_tasks == 1
    assert summaries["code_understanding"].accuracy == 0.0


def test_category_aggregation_returns_empty_dict_for_empty_records(
    aggregator,
):
    assert aggregator.aggregate_by_category([]) == {}
