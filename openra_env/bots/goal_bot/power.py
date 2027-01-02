from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.items import POWER_PLANT
from openra_env.models import OpenRAObservation


class Power(Goal):
    def __init__(self, name: str, margin: int, after: Goal | None = None):
        super().__init__(name, after)
        self.margin = margin

    def achieved(self, obs: OpenRAObservation) -> bool:
        return obs.economy.power_provided - obs.economy.power_drained >= self.margin

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [Want(POWER_PLANT, POWER_PLANT.owned(obs) + (0 if self.achieved(obs) else 1))]
