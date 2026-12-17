from typing import Literal

from pydantic import BaseModel, Field

CostSource = Literal["provider_usage", "tool", "unknown"]


class ExecutionResult(BaseModel):
    """Normalized result of executing a selected strategy."""

    success: bool

    output: str | None = None

    # Time spent executing the selected strategy.
    latency_ms: float = Field(ge=0.0)

    # None means actual cost could not be established.
    actual_cost: float | None = Field(default=None, ge=0.0)

    # Identifies how actual_cost was established.
    cost_source: CostSource = "unknown"

    # Available when a real provider reports token usage.
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    # Derived from provider tokens and configured rates, not an invoice amount.
    usage_estimated_cost: float | None = Field(default=None, ge=0.0)

    error: str | None = None
