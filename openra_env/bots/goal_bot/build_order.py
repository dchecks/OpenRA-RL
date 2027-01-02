from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.models import OpenRAObservation


class BuildOrder(Goal):
    def __init__(self, name: str, steps: list[Want], after: Goal | None = None):
        super().__init__(name, after)
        self.steps = steps

    def achieved(self, obs: OpenRAObservation) -> bool:
        return all(step.met(obs) for step in self.steps)

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return self.steps
