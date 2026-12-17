
import re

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

    _DIRECT_CALCULATION_PREFIX = re.compile(
        r"(?:(?:please\s+)?(?:calculate|compute|evaluate|solve)|"
        r"what\s+is|what's|how\s+much\s+is)"
        r"(?:\s+the\s+value\s+of)?",
        re.IGNORECASE,
    )
    _CODE_PATTERNS = (
        re.compile(r"\bdef\s+[A-Za-z_]\w*\s*\("),
        re.compile(r"\bclass\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?\s*:"),
        re.compile(r"\bfrom\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s+import\b"),
        re.compile(r"\bimport\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"),
        re.compile(r"\bfunction\s+[A-Za-z_$][\w$]*\s*\("),
    )

    def extract(self, task: Task) -> TaskFeatures:
        """Convert task information into routing features."""

        text = task.input.strip()
        words = text.split()
        expression = extract_arithmetic_expression(text)
        is_calculable = self._is_direct_calculation_request(text, expression)

        has_math_expression = task.task_type == TaskType.MATH or expression is not None

        code_indicators = (
            task.task_type == TaskType.CODE
            or "```" in text
            or any(pattern.search(text) for pattern in self._CODE_PATTERNS)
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

    def _is_direct_calculation_request(
        self,
        text: str,
        expression: str | None,
    ) -> bool:
        """Allow tool routing only for an expression or direct calculation ask."""

        if expression is None:
            return False

        if expression.strip() == text.strip():
            return True

        match = re.search(re.escape(expression), text)
        if match is None:
            return False

        prefix = text[: match.start()].strip()
        suffix = text[match.end() :].strip()
        prefix_is_direct = (
            not prefix or self._DIRECT_CALCULATION_PREFIX.fullmatch(prefix) is not None
        )
        suffix_is_punctuation = re.fullmatch(r"[?.!]*", suffix) is not None

        return prefix_is_direct and suffix_is_punctuation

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
