
from decisionmesh.features import TaskFeatures
from decisionmesh.models import Decision, Strategy, Task, TaskType


class DeterministicRouter:
    """Route tasks using explicit, extracted features."""

    def route(self, task: Task, features: TaskFeatures) -> Decision:
        """Select an execution strategy using task metadata and features."""

        if features.is_calculable_expression:
            return Decision(
                strategy=Strategy.TOOL,
                model=None,
                confidence=0.99,
                estimated_cost=0.0,
                reason="Supported arithmetic expression routed to calculator.",
            )

        if (
            task.task_type == TaskType.MATH
            or task.task_type == TaskType.CODE
            or features.has_code_indicators
        ):
            return Decision(
                strategy=Strategy.STRONG_MODEL,
                model="strong-model",
                confidence=0.80,
                estimated_cost=0.01,
                reason="Specialized task requires the strong model.",
            )

        if features.estimated_complexity < 0.4:
            return Decision(
                strategy=Strategy.CHEAP_MODEL,
                model="cheap-model",
                confidence=0.85,
                estimated_cost=0.001,
                reason="Low extracted complexity routed to the cheap model.",
            )

        return Decision(
            strategy=Strategy.STRONG_MODEL,
            model="strong-model",
            confidence=0.80,
            estimated_cost=0.01,
            reason="Higher extracted complexity routed to the strong model.",
        )
