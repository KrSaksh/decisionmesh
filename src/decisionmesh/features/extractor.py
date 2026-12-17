
import ast

from pydantic import BaseModel, Field

from decisionmesh.models import Task, TaskType
from decisionmesh.tools.arithmetic import extract_arithmetic_expression


class TaskFeatures(BaseModel):
    """Deterministic features extracted from a task."""

    input_length: int = Field(ge=1)
    word_count: int = Field(ge=1)
    has_math_expression: bool
    is_calculable_expression: bool
    has_code_indicators: bool
    estimated_complexity: float = Field(ge=0.0, le=1.0)


class FeatureExtractor:
    """Extract deterministic routing features from a task."""

    _ALLOWED_AST_NODES = (
        ast.Expression,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.USub,
        ast.UAdd,
    )

    def extract(self, task: Task) -> TaskFeatures:
        """Convert task information into routing features."""

        text = task.input.strip()
        words = text.split()
        lower_text = text.lower()

        is_calculable = extract_arithmetic_expression(text) is not None

        has_math_expression = (
            task.task_type == TaskType.MATH or is_calculable
        )

        code_indicators = (
            task.task_type == TaskType.CODE
            or "```" in text
            or any(
                self._contains_code_pattern(lower_text, pattern)
                for pattern in (
                    "def ",
                    "class ",
                    "import ",
                    "function ",
                )
            )
        )

        estimated_complexity = self._estimate_complexity(
            task=task,
            input_length=len(text),
            word_count=len(words),
            has_code_indicators=code_indicators,
        )

        return TaskFeatures(
            input_length=len(text),
            word_count=len(words),
            has_math_expression=has_math_expression,
            is_calculable_expression=is_calculable,
            has_code_indicators=code_indicators,
            estimated_complexity=estimated_complexity,
        )

    def _is_calculable_expression(self, text: str) -> bool:
        """Check whether the input contains only supported arithmetic syntax."""

        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError:
            return False

        nodes = list(ast.walk(tree))

        if not any(isinstance(node, (ast.BinOp, ast.UnaryOp)) for node in nodes):
            return False

        for node in nodes:
            if not isinstance(node, self._ALLOWED_AST_NODES):
                return False

            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool):
                    return False

                if not isinstance(node.value, (int, float)):
                    return False

        return True

    def _contains_code_pattern(self, text: str, pattern: str) -> bool:
        """Check for basic code-related patterns."""

        return pattern in text

    def _estimate_complexity(
        self,
        task: Task,
        input_length: int,
        word_count: int,
        has_code_indicators: bool,
    ) -> float:
        """Estimate complexity using explicit deterministic signals."""

        if task.task_type == TaskType.MATH:
            return 0.1

        if has_code_indicators:
            return 0.8

        if word_count <= 6:
            return 0.2

        if input_length <= 80:
            return 0.4

        return 0.7
