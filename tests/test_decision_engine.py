
from decisionmesh.decision import DecisionEngine
from decisionmesh.features import FeatureExtractor
from decisionmesh.models import Strategy, Task, TaskType
from decisionmesh.router import DeterministicRouter


def decide(task: Task):
    engine = DecisionEngine(DeterministicRouter())
    features = FeatureExtractor().extract(task)
    return engine.decide(task, features)


def test_decision_engine_routes_math_task():
    task = Task(
        id="task-1",
        input="10 + 5",
        task_type=TaskType.MATH,
    )

    decision = decide(task)

    assert decision.strategy == Strategy.TOOL
    assert decision.confidence == 0.99
    assert decision.estimated_cost == 0.0


def test_decision_engine_routes_low_complexity_task():
    task = Task(id="task-2", input="Hello")

    decision = decide(task)

    assert decision.strategy == Strategy.CHEAP_MODEL
    assert decision.model == "cheap-model"


def test_decision_engine_routes_high_complexity_task():
    task = Task(
        id="task-3",
        input="Explain distributed systems and their failure handling mechanisms.",
    )

    decision = decide(task)

    assert decision.strategy == Strategy.STRONG_MODEL
    assert decision.model == "strong-model"
