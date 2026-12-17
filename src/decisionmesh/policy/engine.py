from decisionmesh.models import Decision
from decisionmesh.policy.confidence import ConfidencePolicy
from decisionmesh.policy.fallback import FallbackPolicy


class PolicyEngine:
    """Coordinate route-confidence checks and bounded execution fallback."""

    def __init__(
        self,
        confidence_policy: ConfidencePolicy,
        fallback_policy: FallbackPolicy,
    ) -> None:
        self.confidence_policy = confidence_policy
        self.fallback_policy = fallback_policy

    def apply(self, decision: Decision) -> Decision:
        """Choose the route to execute before the first attempt."""
        if self.confidence_policy.accepts(decision):
            return decision

        return self.fallback_policy.apply(decision)

    def apply_after_execution_failure(self, decision: Decision) -> Decision:
        """Choose at most one stronger route after a failed cheap-model attempt."""
        return self.fallback_policy.apply_after_execution_failure(decision)
