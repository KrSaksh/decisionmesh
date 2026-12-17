from enum import Enum

from pydantic import BaseModel, Field

# Illustrative cost units for local routing comparisons, not provider prices.
TOOL_ESTIMATED_COST = 0.0
CHEAP_MODEL_ESTIMATED_COST = 0.001
STRONG_MODEL_ESTIMATED_COST = 0.01


class Strategy(str, Enum):
    CHEAP_MODEL = "cheap_model"
    STRONG_MODEL = "strong_model"
    TOOL = "tool"
    ESCALATE = "escalate"

class Decision(BaseModel):
    strategy: Strategy
    model: str | None = None
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Heuristic confidence that the selected route is appropriate; "
            "this is not calibrated answer-quality confidence."
        ),
    )
    estimated_cost: float = Field(ge=0.0)
    reason: str = Field(min_length=1)
