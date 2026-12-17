
from collections import Counter
from math import floor

from pydantic import BaseModel, Field


class BenchmarkRecord(BaseModel):
    task_id: str = Field(min_length=1)
    success: bool
    is_correct: bool
    latency_ms: float = Field(ge=0.0)

    strategy: str = Field(min_length=1)

    estimated_cost: float | None = Field(default=None, ge=0.0)
    actual_cost: float | None = Field(default=None, ge=0.0)
    category: str = Field(default="uncategorized", min_length=1)


class MetricsSummary(BaseModel):
    total_tasks: int
    correct_tasks: int
    accuracy: float

    successful_executions: int
    execution_success_rate: float

    average_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None

    estimated_cost_total: float
    estimated_cost_known_count: int

    actual_cost_total_known: float
    actual_cost_known_count: int
    actual_cost_unknown_count: int

    strategy_distribution: dict[str, int]


class MetricsAggregator:
    """
    Aggregates benchmark observations into comparable metrics.

    Cost totals include only records with known cost values.
    Unknown costs are counted separately and are never treated as zero.
    """

    def aggregate(
        self,
        records: list[BenchmarkRecord],
    ) -> MetricsSummary:

        total = len(records)

        if total == 0:
            return MetricsSummary(
                total_tasks=0,
                correct_tasks=0,
                accuracy=0.0,
                successful_executions=0,
                execution_success_rate=0.0,
                average_latency_ms=None,
                p50_latency_ms=None,
                p95_latency_ms=None,
                p99_latency_ms=None,
                estimated_cost_total=0.0,
                estimated_cost_known_count=0,
                actual_cost_total_known=0.0,
                actual_cost_known_count=0,
                actual_cost_unknown_count=0,
                strategy_distribution={},
            )

        correct = sum(record.is_correct for record in records)
        successful = sum(record.success for record in records)

        latencies = [record.latency_ms for record in records]

        estimated_costs = [
            record.estimated_cost
            for record in records
            if record.estimated_cost is not None
        ]

        actual_costs = [
            record.actual_cost
            for record in records
            if record.actual_cost is not None
        ]

        strategies = Counter(record.strategy for record in records)

        return MetricsSummary(
            total_tasks=total,
            correct_tasks=correct,
            accuracy=correct / total,
            successful_executions=successful,
            execution_success_rate=successful / total,
            average_latency_ms=sum(latencies) / total,
            p50_latency_ms=self._percentile(latencies, 0.50),
            p95_latency_ms=self._percentile(latencies, 0.95),
            p99_latency_ms=self._percentile(latencies, 0.99),
            estimated_cost_total=sum(estimated_costs),
            estimated_cost_known_count=len(estimated_costs),
            actual_cost_total_known=sum(actual_costs),
            actual_cost_known_count=len(actual_costs),
            actual_cost_unknown_count=total - len(actual_costs),
            strategy_distribution=dict(strategies),
        )


    def aggregate_by_category(
        self,
        records: list[BenchmarkRecord],
    ) -> dict[str, MetricsSummary]:
        grouped: dict[str, list[BenchmarkRecord]] = {}

        for record in records:
            grouped.setdefault(record.category, []).append(record)

        return {
            category: self.aggregate(category_records)
            for category, category_records in sorted(grouped.items())
        }

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float | None:
        if not values:
            return None

        ordered = sorted(values)

        if len(ordered) == 1:
            return ordered[0]

        # Linear interpolation between adjacent observations.
        position = (len(ordered) - 1) * percentile
        lower_index = floor(position)
        upper_index = min(lower_index + 1, len(ordered) - 1)

        fraction = position - lower_index

        return (
            ordered[lower_index]
            + fraction * (ordered[upper_index] - ordered[lower_index])
        )
