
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
        input_tokens = None
        output_tokens = None
        usage_estimated_cost = None

        try:
            if decision.strategy == Strategy.CHEAP_MODEL:
                response = self.cheap_model.generate_with_usage(task.input)

                actual_cost = None
                cost_source = "unknown"

            elif decision.strategy == Strategy.STRONG_MODEL:
                response = self.strong_model.generate_with_usage(task.input)

                actual_cost = None
                cost_source = "unknown"

            elif decision.strategy == Strategy.TOOL:
                response = None
                output = str(self.calculator.calculate(task.input))

                actual_cost = 0.0
                cost_source = "tool"

            else:
                raise ValueError(
                    f"Unsupported execution strategy: {decision.strategy}"
                )

            if response is not None:
                output = response.text
                input_tokens = response.input_tokens
                output_tokens = response.output_tokens
                usage_estimated_cost = response.usage_estimated_cost

            if (
                decision.strategy in (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL)
                and not output.strip()
            ):
                raise ValueError("Model returned an empty response.")

            latency_ms = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                success=True,
                output=output,
                latency_ms=latency_ms,
                actual_cost=actual_cost,
                cost_source=cost_source,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_estimated_cost=usage_estimated_cost,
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
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_estimated_cost=usage_estimated_cost,
                error=str(exc),
            )
