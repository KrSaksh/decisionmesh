
import pytest

from benchmarks.datasets import EvaluationType
from benchmarks.evaluation import Evaluator


@pytest.fixture
def evaluator():
    return Evaluator()


def test_exact_match(evaluator):
    result = evaluator.evaluate(
        output="Hello World",
        expected_output="Hello World",
        evaluation_type=EvaluationType.EXACT_MATCH,
    )

    assert result.is_correct is True
    assert result.score == 1.0


def test_exact_match_ignores_case_and_whitespace(evaluator):
    result = evaluator.evaluate(
        output="  HELLO   world  ",
        expected_output="hello world",
        evaluation_type=EvaluationType.EXACT_MATCH,
    )

    assert result.is_correct is True


def test_exact_match_rejects_different_text(evaluator):
    result = evaluator.evaluate(
        output="Hello",
        expected_output="Hello World",
        evaluation_type=EvaluationType.EXACT_MATCH,
    )

    assert result.is_correct is False
    assert result.score == 0.0


def test_numeric_exact_match(evaluator):
    result = evaluator.evaluate(
        output="408",
        expected_output="408",
        evaluation_type=EvaluationType.NUMERIC,
    )

    assert result.is_correct is True


def test_numeric_match_within_tolerance(evaluator):
    result = evaluator.evaluate(
        output="25.005",
        expected_output="25",
        evaluation_type=EvaluationType.NUMERIC,
        numeric_tolerance=0.01,
    )

    assert result.is_correct is True


def test_numeric_match_outside_tolerance(evaluator):
    result = evaluator.evaluate(
        output="25.02",
        expected_output="25",
        evaluation_type=EvaluationType.NUMERIC,
        numeric_tolerance=0.01,
    )

    assert result.is_correct is False


def test_numeric_rejects_invalid_output(evaluator):
    result = evaluator.evaluate(
        output="twenty five",
        expected_output="25",
        evaluation_type=EvaluationType.NUMERIC,
    )

    assert result.is_correct is False


@pytest.mark.parametrize("output", ["nan", "inf", "-inf"])
def test_numeric_rejects_non_finite_output(evaluator, output):
    result = evaluator.evaluate(
        output=output,
        expected_output="25",
        evaluation_type=EvaluationType.NUMERIC,
    )

    assert result.is_correct is False


def test_contains_match(evaluator):
    result = evaluator.evaluate(
        output="The capital of France is Paris.",
        expected_output="Paris",
        evaluation_type=EvaluationType.CONTAINS,
    )

    assert result.is_correct is True


def test_contains_ignores_case(evaluator):
    result = evaluator.evaluate(
        output="The answer is PARIS.",
        expected_output="paris",
        evaluation_type=EvaluationType.CONTAINS,
    )

    assert result.is_correct is True


def test_contains_rejects_missing_phrase(evaluator):
    result = evaluator.evaluate(
        output="The capital of France is London.",
        expected_output="Paris",
        evaluation_type=EvaluationType.CONTAINS,
    )

    assert result.is_correct is False


@pytest.mark.parametrize("output", [None, "", "   "])
def test_empty_output_is_incorrect(evaluator, output):
    result = evaluator.evaluate(
        output=output,
        expected_output="5",
        evaluation_type=EvaluationType.NUMERIC,
    )

    assert result.is_correct is False
    assert result.score == 0.0


def test_negative_tolerance_is_rejected(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate(
            output="25",
            expected_output="25",
            evaluation_type=EvaluationType.NUMERIC,
            numeric_tolerance=-0.1,
        )
