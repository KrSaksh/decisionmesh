
import math

from pydantic import BaseModel, Field

from benchmarks.datasets import EvaluationType


class EvaluationResult(BaseModel):
    is_correct: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class Evaluator:
    """
    Evaluates model outputs against expected benchmark outputs.

    Supported evaluation strategies:
    - EXACT_MATCH: Case-insensitive text comparison with whitespace normalization.
    - NUMERIC: Numeric comparison with configurable absolute tolerance.
    - CONTAINS: Case-insensitive substring matching.
    """

    def evaluate(
        self,
        output: str | None,
        expected_output: str,
        evaluation_type: EvaluationType,
        numeric_tolerance: float = 0.0,
    ) -> EvaluationResult:

        if numeric_tolerance < 0:
            raise ValueError("numeric_tolerance cannot be negative")

        if not output or not output.strip():
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                reason="Model returned an empty output.",
            )

        if evaluation_type == EvaluationType.EXACT_MATCH:
            return self._evaluate_exact_match(output, expected_output)

        if evaluation_type == EvaluationType.NUMERIC:
            return self._evaluate_numeric(
                output,
                expected_output,
                numeric_tolerance,
            )

        if evaluation_type == EvaluationType.CONTAINS:
            return self._evaluate_contains(output, expected_output)

        raise ValueError(f"Unsupported evaluation type: {evaluation_type}")

    @staticmethod
    def _evaluate_exact_match(
        output: str,
        expected_output: str,
    ) -> EvaluationResult:
        actual = " ".join(output.split()).casefold()
        expected = " ".join(expected_output.split()).casefold()

        is_correct = actual == expected

        return EvaluationResult(
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            reason=(
                "Exact match."
                if is_correct
                else "Output does not match the expected text."
            ),
        )

    @staticmethod
    def _evaluate_numeric(
        output: str,
        expected_output: str,
        tolerance: float,
    ) -> EvaluationResult:
        try:
            actual = float(output.strip())
            expected = float(expected_output.strip())
        except ValueError:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                reason="Output or expected answer is not a valid number.",
            )

        if not math.isfinite(actual) or not math.isfinite(expected):
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                reason="Non-finite numeric values are not supported.",
            )

        is_correct = math.isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=tolerance,
        )

        return EvaluationResult(
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            reason=(
                "Numeric answer is within tolerance."
                if is_correct
                else "Numeric answer is outside the allowed tolerance."
            ),
        )

    @staticmethod
    def _evaluate_contains(
        output: str,
        expected_output: str,
    ) -> EvaluationResult:
        actual = " ".join(output.split()).casefold()
        expected = " ".join(expected_output.split()).casefold()

        is_correct = bool(expected) and expected in actual

        return EvaluationResult(
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            reason=(
                "Expected phrase found in output."
                if is_correct
                else "Expected phrase was not found in output."
            ),
        )
