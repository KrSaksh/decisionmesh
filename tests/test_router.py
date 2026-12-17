
from decisionmesh.features import FeatureExtractor, TaskFeatures
from decisionmesh.models import Strategy, Task, TaskType
from decisionmesh.router import DeterministicRouter


def route(task: Task):
    features = FeatureExtractor().extract(task)
    return DeterministicRouter().route(task, features)


def test_math_expression_routes_to_tool():
    task = Task(
        id="math-001",
        input="17 * 24",
        task_type=TaskType.MATH,
        complexity=0.9,
    )

    decision = route(task)

    assert decision.strategy == Strategy.TOOL
    assert decision.model is None


def test_math_question_routes_to_strong_model():
    task = Task(
        id="math-002",
        input="Calculate the area of a circle",
        task_type=TaskType.MATH,
    )

    decision = route(task)

    assert decision.strategy == Strategy.STRONG_MODEL


def test_math_explanation_with_expression_routes_to_strong_model():
    task = Task(
        id="math-003",
        input="Explain why 2 + 2 equals 4.",
        task_type=TaskType.MATH,
    )

    decision = route(task)

    assert decision.strategy == Strategy.STRONG_MODEL


def test_code_task_routes_to_strong_model():
    task = Task(
        id="code-001",
        input="Write a function to sort a list",
        task_type=TaskType.CODE,
        complexity=0.1,
    )

    decision = route(task)

    assert decision.strategy == Strategy.STRONG_MODEL


def test_low_extracted_complexity_routes_to_cheap_model():
    task = Task(
        id="cheap-001",
        input="What is the capital of France?",
        complexity=0.9,
    )

    decision = route(task)

    assert decision.strategy == Strategy.CHEAP_MODEL
    assert decision.model == "cheap-model"


def test_high_extracted_complexity_routes_to_strong_model():
    task = Task(
        id="strong-001",
        input="Explain how distributed systems handle failures, consensus, replication, and network partitions.",
        complexity=0.1,
    )

    decision = route(task)

    assert decision.strategy == Strategy.STRONG_MODEL
    assert decision.model == "strong-model"


def test_short_classification_routes_to_cheap_model():
    task = Task(
        id="classification-short",
        input="Classify this review as positive or negative.",
        task_type=TaskType.CLASSIFICATION,
    )

    decision = route(task)

    assert decision.strategy == Strategy.CHEAP_MODEL


def test_short_extraction_routes_to_cheap_model():
    task = Task(
        id="extraction-short",
        input="Extract the country: Germany.",
        task_type=TaskType.EXTRACTION,
    )

    decision = route(task)

    assert decision.strategy == Strategy.CHEAP_MODEL


def test_long_classification_routes_to_strong_model():
    task = Task(
        id="classification-long",
        input=(
            "Classify the sentiment of this detailed review and account for "
            "the customer's mixed experience across delivery, product quality, "
            "support, and the final resolution before choosing a label."
        ),
        task_type=TaskType.CLASSIFICATION,
    )

    decision = route(task)

    assert decision.strategy == Strategy.STRONG_MODEL


def test_ordinary_class_mention_does_not_force_strong_model():
    task = Task(
        id="general-class-word",
        input="Class in Python?",
        task_type=TaskType.GENERAL,
    )

    decision = route(task)

    assert decision.strategy == Strategy.CHEAP_MODEL


def test_complexity_boundary():
    router = DeterministicRouter()

    task = Task(id="boundary", input="Boundary test")

    low_features = TaskFeatures(
        input_length=13,
        word_count=2,
        has_math_expression=False,
        is_calculable_expression=False,
        has_code_indicators=False,
        estimated_complexity=0.39,
    )

    high_features = low_features.model_copy(
        update={"estimated_complexity": 0.40}
    )

    low = router.route(task, low_features)
    high = router.route(task, high_features)

    assert low.strategy == Strategy.CHEAP_MODEL
    assert high.strategy == Strategy.STRONG_MODEL
