from decisionmesh.models import STRONG_MODEL_ESTIMATED_COST, Decision, Strategy


class FallbackPolicy:
    """Escalate uncertain or failed cheap routes to the strong model."""

    def apply(self, decision: Decision) -> Decision:
        """Return a safer decision when the original decision is uncertain."""
        if decision.strategy not in (Strategy.CHEAP_MODEL, Strategy.TOOL):
            return decision

        return self._strong_model_fallback(
            decision,
            reason_prefix="Low-confidence fallback",
            estimated_cost=STRONG_MODEL_ESTIMATED_COST,
        )

    def apply_after_execution_failure(self, decision: Decision) -> Decision:
        """Retry a failed cheap-model execution once with the strong model."""
        if decision.strategy != Strategy.CHEAP_MODEL:
            return decision

        return self._strong_model_fallback(
            decision,
            reason_prefix="Cheap-model execution failed; one strong-model retry",
            estimated_cost=decision.estimated_cost + STRONG_MODEL_ESTIMATED_COST,
        )

    @staticmethod
    def _strong_model_fallback(
        decision: Decision,
        reason_prefix: str,
        estimated_cost: float,
    ) -> Decision:
        return Decision(
            strategy=Strategy.STRONG_MODEL,
            model="strong-model",
            confidence=decision.confidence,
            estimated_cost=estimated_cost,
            reason=f"{reason_prefix}: {decision.reason}",
        )
