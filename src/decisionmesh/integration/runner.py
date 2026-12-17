
from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration.result import IntegrationResult
from decisionmesh.models import ExecutionResult, Task
from decisionmesh.policy import PolicyEngine


class IntegrationRunner:
    """Run tasks through feature extraction, routing, policy, and execution."""

    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        decision_engine: DecisionEngine,
        policy_engine: PolicyEngine,
        executor: Executor,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.decision_engine = decision_engine
        self.policy_engine = policy_engine
        self.executor = executor

    def run(self, task: Task) -> IntegrationResult:
        features = self.feature_extractor.extract(task)

        initial_decision = self.decision_engine.decide(task, features)
        final_decision = self.policy_engine.apply(initial_decision)
        fallback_reason = (
            final_decision.reason
            if final_decision.strategy != initial_decision.strategy
            else None
        )

        execution = self.executor.execute(task, final_decision)
        attempt_count = 1

        if not execution.success:
            retry_decision = self.policy_engine.apply_after_execution_failure(
                final_decision
            )
            if retry_decision != final_decision:
                fallback_reason = retry_decision.reason
                retry_execution = self.executor.execute(task, retry_decision)
                execution = self._combine_attempts(execution, retry_execution)
                final_decision = retry_decision
                attempt_count += 1

        return IntegrationResult(
            task_id=task.id,
            task_type=task.task_type,
            input=task.input,
            features=features,
            initial_strategy=initial_decision.strategy,
            final_strategy=final_decision.strategy,
            confidence=initial_decision.confidence,
            success=execution.success,
            output=execution.output,
            latency_ms=execution.latency_ms,
            attempt_count=attempt_count,
            fallback_reason=fallback_reason,
            estimated_cost=final_decision.estimated_cost,
            actual_cost=execution.actual_cost,
            cost_source=execution.cost_source,
            input_tokens=execution.input_tokens,
            output_tokens=execution.output_tokens,
            usage_estimated_cost=execution.usage_estimated_cost,
            error=execution.error,
        )

    @staticmethod
    def _combine_attempts(
        first: ExecutionResult,
        second: ExecutionResult,
    ) -> ExecutionResult:
        """Combine observable usage from a failed attempt and its retry."""

        costs_known = first.actual_cost is not None and second.actual_cost is not None
        actual_cost = first.actual_cost + second.actual_cost if costs_known else None
        cost_source = (
            first.cost_source
            if costs_known and first.cost_source == second.cost_source
            else "unknown"
        )

        input_tokens = (
            first.input_tokens + second.input_tokens
            if first.input_tokens is not None and second.input_tokens is not None
            else None
        )
        output_tokens = (
            first.output_tokens + second.output_tokens
            if first.output_tokens is not None and second.output_tokens is not None
            else None
        )
        usage_estimated_cost = (
            first.usage_estimated_cost + second.usage_estimated_cost
            if first.usage_estimated_cost is not None
            and second.usage_estimated_cost is not None
            else None
        )

        return ExecutionResult(
            success=second.success,
            output=second.output,
            latency_ms=first.latency_ms + second.latency_ms,
            actual_cost=actual_cost,
            cost_source=cost_source,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_estimated_cost=usage_estimated_cost,
            error=second.error,
        )
