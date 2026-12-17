
from pydantic import BaseModel, Field

from benchmarks.datasets import BenchmarkCase
from benchmarks.evaluation import EvaluationResult, Evaluator
from decisionmesh.integration import IntegrationRunner
from decisionmesh.integration.result import IntegrationResult


class DecisionMeshBenchmarkResult(BaseModel):
    task_id: str = Field(min_length=1)
    integration_result: IntegrationResult
    evaluation: EvaluationResult
    category: str = Field(min_length=1)


class DecisionMeshBenchmarkRunner:
    """
    Runs benchmark cases through the complete DecisionMesh pipeline.

    The runner delegates feature extraction, routing, policy application,
    and execution to the existing IntegrationRunner.

    It then evaluates the execution output against the expected benchmark
    output using the shared Evaluator.
    """

    def __init__(
        self,
        integration_runner: IntegrationRunner,
        evaluator: Evaluator | None = None,
    ) -> None:
        self.integration_runner = integration_runner
        self.evaluator = evaluator or Evaluator()

    def run(self, case: BenchmarkCase) -> DecisionMeshBenchmarkResult:
        # Execute the task through the complete DecisionMesh pipeline.
        integration_result = self.integration_runner.run(case.task)

        # Evaluate the resulting output against the expected answer.
        evaluation = self.evaluator.evaluate(
            output=integration_result.output,
            expected_output=case.expected_output,
            evaluation_type=case.evaluation_type,
            numeric_tolerance=case.numeric_tolerance,
        )

        return DecisionMeshBenchmarkResult(
            task_id=case.task.id,
            integration_result=integration_result,
            evaluation=evaluation,
            category=case.category,
        )
