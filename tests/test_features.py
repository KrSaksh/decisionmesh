
from decisionmesh.features import FeatureExtractor
from decisionmesh.models import Task, TaskType


def test_extracts_basic_text_features():
    features = FeatureExtractor().extract(
        Task(id="task-1", input="Hello world")
    )

    assert features.input_length == 11
    assert features.word_count == 2
    assert features.has_math_expression is False
    assert features.is_calculable_expression is False
    assert features.has_code_indicators is False
    assert features.estimated_complexity == 0.2


def test_detects_calculable_math_expression():
    features = FeatureExtractor().extract(
        Task(id="task-2", input="10 + 20 * 3", task_type=TaskType.MATH)
    )

    assert features.has_math_expression is True
    assert features.is_calculable_expression is True
    assert features.estimated_complexity == 0.1


def test_detects_math_intent_without_calculable_expression():
    features = FeatureExtractor().extract(
        Task(
            id="task-3",
            input="Calculate the area of a circle",
            task_type=TaskType.MATH,
        )
    )

    assert features.has_math_expression is True
    assert features.is_calculable_expression is False


def test_detects_code_indicators():
    features = FeatureExtractor().extract(
        Task(
            id="task-4",
            input="def calculate_total(items): return sum(items)",
            task_type=TaskType.CODE,
        )
    )

    assert features.has_code_indicators is True
    assert features.estimated_complexity == 0.8


def test_detects_longer_general_task():
    features = FeatureExtractor().extract(
        Task(
            id="task-5",
            input=(
                "Explain how distributed systems handle failures, "
                "consensus, replication, and network partitions."
            ),
        )
    )

    assert features.word_count > 5
    assert features.input_length > 80
    assert features.estimated_complexity == 0.7


def test_rejects_natural_language_as_calculable_expression():
    features = FeatureExtractor().extract(
        Task(id="task-6", input="What is 10 plus 20?")
    )

    assert features.is_calculable_expression is False


def test_rejects_unsupported_python_expression():
    features = FeatureExtractor().extract(
        Task(id="task-7", input="__import__('os')")
    )

    assert features.is_calculable_expression is False


def test_detects_math_expression_inside_natural_language():
    features = FeatureExtractor().extract(
        Task(
            id="task-8",
            input="Calculate 17 * 23",
            task_type=TaskType.MATH,
        )
    )

    assert features.has_math_expression is True
    assert features.is_calculable_expression is True


def test_detects_math_question_inside_natural_language():
    features = FeatureExtractor().extract(
        Task(
            id="task-9",
            input="What is 10 + 20?",
        )
    )

    assert features.is_calculable_expression is True


def test_does_not_mark_math_inside_explanation_as_tool_calculable():
    features = FeatureExtractor().extract(
        Task(id="task-10", input="Explain why 2 + 2 equals 4.")
    )

    assert features.has_math_expression is True
    assert features.is_calculable_expression is False


def test_does_not_mark_mixed_calculation_and_explanation_as_tool_calculable():
    features = FeatureExtractor().extract(
        Task(
            id="task-11",
            input="Calculate 17 * 23 and explain the method.",
            task_type=TaskType.MATH,
        )
    )

    assert features.has_math_expression is True
    assert features.is_calculable_expression is False


def test_direct_natural_language_calculation_is_tool_calculable():
    features = FeatureExtractor().extract(
        Task(id="task-12", input="Please calculate the value of 10 + 20?")
    )

    assert features.is_calculable_expression is True


def test_does_not_treat_class_mention_as_code():
    features = FeatureExtractor().extract(
        Task(id="task-13", input="Explain the class of a Python object.")
    )

    assert features.has_code_indicators is False


def test_detects_class_definition_as_code():
    features = FeatureExtractor().extract(
        Task(id="task-14", input="class User: pass")
    )

    assert features.has_code_indicators is True
