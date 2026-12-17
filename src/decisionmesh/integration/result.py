
from pydantic import BaseModel, Field

from decisionmesh.features import TaskFeatures
from decisionmesh.models import Strategy, TaskType
from decisionmesh.models.execution import CostSource


class IntegrationResult(BaseModel):
    """Capture routing, extracted features, and execution for one task."""

    task_id: str = Field(min_length=1)
    task_type: TaskType
    input: str = Field(min_length=1)

    features: TaskFeatures

    initial_strategy: Strategy
    final_strategy: Strategy
    confidence: float = Field(ge=0.0, le=1.0)

    success: bool
    output: str | None = None

    # Total execution time across attempts, not total API request time.
    latency_ms: float = Field(ge=0.0)
    attempt_count: int = Field(default=1, ge=1)
    fallback_reason: str | None = None

    # Estimated cost from all selected execution attempts.
    estimated_cost: float = Field(ge=0.0)

    # Actual cost is unknown until provider usage is available.
    actual_cost: float | None = Field(default=None, ge=0.0)
    cost_source: CostSource = "unknown"

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    usage_estimated_cost: float | None = Field(default=None, ge=0.0)

    error: str | None = None
