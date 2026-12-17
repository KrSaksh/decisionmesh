from collections import deque
from collections.abc import Callable, Sequence

from decisionmesh.models.llm import ModelResponse, ModelRunner


def balanced_sample[T](
    items: Sequence[T],
    limit: int | None,
    *,
    group_key: Callable[[T], str],
) -> list[T]:
    """Take a deterministic round-robin sample across item groups."""
    if limit is not None and limit < 1:
        raise ValueError("Sample limit must be at least 1.")
    if limit is None or limit >= len(items):
        return list(items)

    groups: dict[str, deque[T]] = {}
    for item in items:
        groups.setdefault(group_key(item), deque()).append(item)

    selected: list[T] = []
    while len(selected) < limit:
        added_item = False
        for group in groups.values():
            if group and len(selected) < limit:
                selected.append(group.popleft())
                added_item = True
        if not added_item:
            break
    return selected


class ModelCallLimitExceeded(RuntimeError):
    """Raised before a model adapter dispatches beyond its shared call cap."""


class ModelCallBudget:
    """Count model dispatch attempts and enforce an optional hard ceiling."""

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None and limit < 1:
            raise ValueError("Model call limit must be at least 1.")
        self.limit = limit
        self.calls_made = 0

    @property
    def remaining(self) -> int | None:
        if self.limit is None:
            return None
        return self.limit - self.calls_made

    def can_reserve(self, calls: int) -> bool:
        if calls < 0:
            raise ValueError("Reserved call count cannot be negative.")
        return self.remaining is None or self.remaining >= calls

    def consume(self) -> None:
        if self.limit is not None and self.calls_made >= self.limit:
            raise ModelCallLimitExceeded(
                f"Model call limit of {self.limit} has been reached."
            )
        self.calls_made += 1


class BudgetedModelRunner(ModelRunner):
    """Apply one shared call budget to an existing model adapter."""

    def __init__(self, model: ModelRunner, budget: ModelCallBudget) -> None:
        self.model = model
        self.budget = budget

    @property
    def name(self) -> str:
        return self.model.name

    def generate(self, prompt: str) -> str:
        self.budget.consume()
        return self.model.generate(prompt)

    def generate_with_usage(self, prompt: str) -> ModelResponse:
        self.budget.consume()
        return self.model.generate_with_usage(prompt)
