import pytest

from benchmarks.datasets import build_benchmark_dataset
from benchmarks.model_calls import (
    BudgetedModelRunner,
    ModelCallBudget,
    ModelCallLimitExceeded,
    balanced_sample,
)
from decisionmesh.models.llm import ModelRunner
from scripts.run_benchmark import (
    build_decisionmesh_runner,
    max_model_calls_for_case,
)
from scripts.run_benchmark import (
    parse_args as parse_benchmark_args,
)
from scripts.run_day14 import parse_args as parse_day14_args


class CountingModel(ModelRunner):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "counting-model"

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return "response"


def test_balanced_sample_covers_categories_before_repeating_them():
    dataset = build_benchmark_dataset()

    sample = balanced_sample(
        dataset,
        5,
        group_key=lambda case: case.category,
    )

    assert len(sample) == 5
    assert len({case.category for case in sample}) == 5
    assert [case.task.id for case in sample] == [
        "math-001",
        "general-001",
        "class-001",
        "extract-001",
        "code-001",
    ]


def test_balanced_sample_rejects_nonpositive_limit():
    with pytest.raises(ValueError, match="at least 1"):
        balanced_sample([1, 2], 0, group_key=str)


def test_shared_call_budget_blocks_before_dispatching_over_cap():
    first = CountingModel()
    second = CountingModel()
    budget = ModelCallBudget(limit=1)
    first_runner = BudgetedModelRunner(first, budget)
    second_runner = BudgetedModelRunner(second, budget)

    assert first_runner.generate("one") == "response"
    with pytest.raises(ModelCallLimitExceeded, match="limit of 1"):
        second_runner.generate("two")

    assert budget.calls_made == 1
    assert first.calls == 1
    assert second.calls == 0


def test_benchmark_call_estimate_includes_baseline_and_possible_retry():
    dataset = build_benchmark_dataset()
    runner = build_decisionmesh_runner(CountingModel(), CountingModel())

    # First sample item is a calculator route (baseline model only); the next
    # general task uses a model and reserves one possible retry.
    assert max_model_calls_for_case(dataset[0], runner) == 1
    assert max_model_calls_for_case(dataset[20], runner) == 3


def test_benchmark_openai_mode_requires_a_call_limit(monkeypatch):
    monkeypatch.setenv("DECISIONMESH_PROVIDER", "openai")

    with pytest.raises(SystemExit):
        parse_benchmark_args(["--limit", "5"])

    args = parse_benchmark_args(["--limit", "5", "--max-model-calls", "15"])
    assert args.limit == 5
    assert args.max_model_calls == 15


def test_day14_openai_mode_requires_a_call_limit(monkeypatch):
    monkeypatch.setenv("DECISIONMESH_PROVIDER", "openai")

    with pytest.raises(SystemExit):
        parse_day14_args(["--limit", "5"])

    args = parse_day14_args(["--limit", "5", "--max-model-calls", "15"])
    assert args.limit == 5
    assert args.max_model_calls == 15
