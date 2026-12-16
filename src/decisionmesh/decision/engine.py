
from decisionmesh.features import TaskFeatures
from decisionmesh.models import Decision, Task
from decisionmesh.router import DeterministicRouter


class DecisionEngine:
    """Coordinate task routing and produce execution decisions."""

    def __init__(self, router: DeterministicRouter):
        self.router = router

    def decide(self, task: Task, features: TaskFeatures) -> Decision:
        """Produce an execution decision using extracted features."""

        return self.router.route(task, features)
