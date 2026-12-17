
import time

from pydantic import BaseModel, Field

from benchmarks.datasets import BenchmarkCase
from benchmarks.evaluation import EvaluationResult, Evaluator
from decisionmesh.models import ExecutionResult
from decisionmesh.models.llm import ModelRunner


class BaselineResult(BaseModel):
    task_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    execution: ExecutionResult
    evaluation: EvaluationResult
    category: str = Field(min_length=1)


class StrongModelBaselineRunner:
    """
    Baseline strategy that always uses the strong model.
    It deliberately does not inspect task complexity or task type.
    """

    def __init__(
        self,
        strong_model: ModelRunner,
        evaluator: Evaluator | None = None,
    ) -> None:
        self.strong_model = strong_model
        self.evaluator = evaluator or Evaluator()

    def run(self, case: BenchmarkCase) -> BaselineResult:
        start = time.perf_counter()

        try:
            output = self.strong_model.generate(case.task.input)
            latency_ms = (time.perf_counter() - start) * 1000

            execution = ExecutionResult(
                success=True,
                output=output,
                latency_ms=latency_ms,
                actual_cost=None,
                cost_source="unknown",
            )

        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start) * 1000

            execution = ExecutionResult(
                success=False,
                output=None,
                latency_ms=latency_ms,
                actual_cost=None,
                cost_source="unknown",
                error=str(exc),
            )

        evaluation = self.evaluator.evaluate(
            output=execution.output,
            expected_output=case.expected_output,
            evaluation_type=case.evaluation_type,
            numeric_tolerance=case.numeric_tolerance,
        )

        return BaselineResult(
            task_id=case.task.id,
            model_name=self.strong_model.name,
            execution=execution,
            evaluation=evaluation,
            category=case.category,
        )
