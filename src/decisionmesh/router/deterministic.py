
from decisionmesh.features import TaskFeatures
from decisionmesh.models import (
    CHEAP_MODEL_ESTIMATED_COST,
    STRONG_MODEL_ESTIMATED_COST,
    TOOL_ESTIMATED_COST,
    Decision,
    Strategy,
    Task,
    TaskType,
)


class DeterministicRouter:
    """Route tasks using explicit, extracted features."""

    def route(self, task: Task, features: TaskFeatures) -> Decision:
        """Select an execution strategy using task metadata and features."""

        if features.is_calculable_expression:
            return Decision(
                strategy=Strategy.TOOL,
                model=None,
                confidence=0.99,
                estimated_cost=TOOL_ESTIMATED_COST,
                reason="Direct supported arithmetic request routed to calculator.",
            )

        if (
            task.task_type in (TaskType.MATH, TaskType.CODE)
            or features.has_math_expression
            or features.has_code_indicators
        ):
            return Decision(
                strategy=Strategy.STRONG_MODEL,
                model="strong-model",
                confidence=0.80,
                estimated_cost=STRONG_MODEL_ESTIMATED_COST,
                reason="Math or code reasoning requires the strong model.",
            )

        if task.task_type in (TaskType.CLASSIFICATION, TaskType.EXTRACTION):
            if features.estimated_complexity < 0.7:
                return Decision(
                    strategy=Strategy.CHEAP_MODEL,
                    model="cheap-model",
                    confidence=0.85,
                    estimated_cost=CHEAP_MODEL_ESTIMATED_COST,
                    reason=(
                        "Short classification or extraction task routed "
                        "to the cheap model."
                    ),
                )

            return Decision(
                strategy=Strategy.STRONG_MODEL,
                model="strong-model",
                confidence=0.80,
                estimated_cost=STRONG_MODEL_ESTIMATED_COST,
                reason=(
                    "Long classification or extraction task routed "
                    "to the strong model."
                ),
            )

        if features.estimated_complexity < 0.4:
            return Decision(
                strategy=Strategy.CHEAP_MODEL,
                model="cheap-model",
                confidence=0.85,
                estimated_cost=CHEAP_MODEL_ESTIMATED_COST,
                reason="Low extracted complexity routed to the cheap model.",
            )

        return Decision(
            strategy=Strategy.STRONG_MODEL,
            model="strong-model",
            confidence=0.80,
            estimated_cost=STRONG_MODEL_ESTIMATED_COST,
            reason="Higher extracted complexity routed to the strong model.",
        )
