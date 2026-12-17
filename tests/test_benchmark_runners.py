
from benchmarks.datasets import (
    BenchmarkCase,
    EvaluationType,
)
from benchmarks.evaluation import Evaluator
from benchmarks.runners import StrongModelBaselineRunner
from decisionmesh.models import Task
from decisionmesh.models.llm import ModelRunner


class CorrectStrongModel(ModelRunner):
    @property
    def name(self) -> str:
        return "correct-strong-model"

    def generate(self, prompt: str) -> str:
        return "5"


class IncorrectStrongModel(ModelRunner):
    @property
    def name(self) -> str:
        return "incorrect-strong-model"

    def generate(self, prompt: str) -> str:
        return "999"


class FailingStrongModel(ModelRunner):
    @property
    def name(self) -> str:
        return "failing-strong-model"

    def generate(self, prompt: str) -> str:
        raise RuntimeError("Simulated model failure")


def build_case() -> BenchmarkCase:
    return BenchmarkCase(
        task=Task(
            id="benchmark-001",
            input="2 + 3",
        ),
        expected_output="5",
        evaluation_type=EvaluationType.NUMERIC,
    )


def test_baseline_evaluates_correct_output():
    runner = StrongModelBaselineRunner(
        CorrectStrongModel(),
        Evaluator(),
    )

    result = runner.run(build_case())

    assert result.execution.success is True
    assert result.evaluation.is_correct is True
    assert result.evaluation.score == 1.0


def test_baseline_evaluates_incorrect_output():
    runner = StrongModelBaselineRunner(
        IncorrectStrongModel(),
        Evaluator(),
    )

    result = runner.run(build_case())

    assert result.execution.success is True
    assert result.evaluation.is_correct is False
    assert result.evaluation.score == 0.0


def test_baseline_evaluates_failed_execution():
    runner = StrongModelBaselineRunner(
        FailingStrongModel(),
        Evaluator(),
    )

    result = runner.run(build_case())

    assert result.execution.success is False
    assert result.evaluation.is_correct is False
    assert result.evaluation.score == 0.0
