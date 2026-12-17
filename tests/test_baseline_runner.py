from benchmarks.datasets import build_benchmark_dataset
from benchmarks.runners import StrongModelBaselineRunner
from decisionmesh.models.llm import ModelRunner


class StubStrongModel(ModelRunner):
    @property
    def name(self) -> str:
        return "stub-strong-model"

    def generate(self, prompt: str) -> str:
        return "stub response"


class FailingStrongModel(ModelRunner):
    @property
    def name(self) -> str:
        return "failing-strong-model"

    def generate(self, prompt: str) -> str:
        raise RuntimeError("Model unavailable")


def test_baseline_always_uses_strong_model():
    cases = build_benchmark_dataset()
    runner = StrongModelBaselineRunner(StubStrongModel())

    results = [runner.run(case) for case in cases]

    assert len(results) == len(cases)

    for result in results:
        assert result.model_name == "stub-strong-model"
        assert result.execution.success is True


def test_baseline_records_model_failure():
    case = build_benchmark_dataset()[0]
    runner = StrongModelBaselineRunner(FailingStrongModel())

    result = runner.run(case)

    assert result.execution.success is False
    assert result.execution.output is None
    assert result.execution.error == "Model unavailable"
    assert result.execution.actual_cost is None
    assert result.execution.cost_source == "unknown"


def test_baseline_records_unknown_actual_cost():
    case = build_benchmark_dataset()[0]
    runner = StrongModelBaselineRunner(StubStrongModel())

    result = runner.run(case)

    assert result.execution.actual_cost is None
    assert result.execution.cost_source == "unknown"