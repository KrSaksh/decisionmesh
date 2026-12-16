
import time

from decisionmesh.models import Decision, ExecutionResult, Strategy, Task
from decisionmesh.models.llm import ModelRunner
from decisionmesh.tools import Calculator


class Executor:
    """Execute decisions using injected models and tools."""

    def __init__(
        self,
        cheap_model: ModelRunner,
        strong_model: ModelRunner,
        calculator: Calculator,
    ) -> None:
        self.cheap_model = cheap_model
        self.strong_model = strong_model
        self.calculator = calculator

    def execute(self, task: Task, decision: Decision) -> ExecutionResult:
        """Execute a decision and return a normalized result."""

        start = time.perf_counter()

        try:
            if decision.strategy == Strategy.CHEAP_MODEL:
                output = self.cheap_model.generate(task.input)

                actual_cost = None
                cost_source = "unknown"

            elif decision.strategy == Strategy.STRONG_MODEL:
                output = self.strong_model.generate(task.input)

                actual_cost = None
                cost_source = "unknown"

            elif decision.strategy == Strategy.TOOL:
                output = str(self.calculator.calculate(task.input))

                actual_cost = 0.0
                cost_source = "tool"

            else:
                raise ValueError(
                    f"Unsupported execution strategy: {decision.strategy}"
                )

            latency_ms = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                success=True,
                output=output,
                latency_ms=latency_ms,
                actual_cost=actual_cost,
                cost_source=cost_source,
            )

        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start) * 1000

            # A failed execution may still incur provider charges.
            # Without provider usage information, its cost is unknown.
            return ExecutionResult(
                success=False,
                output=None,
                latency_ms=latency_ms,
                actual_cost=None,
                cost_source="unknown",
                error=str(exc),
            )
