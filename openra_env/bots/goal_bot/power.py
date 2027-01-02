from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import OpenRAObservation


class Power(Goal):
    def __init__(self, name: str, margin: int, plants: Sites, after: Goal | None = None):
        super().__init__(name, after)
        self.margin = margin
        self.plants = plants

    def achieved(self, obs: OpenRAObservation) -> bool:
        return obs.economy.power_provided - obs.economy.power_drained >= self.margin

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        count = self.plants.item.owned(obs) + (0 if self.achieved(obs) else 1)
        return [Want(self.plants.item, count, at=self.plants.want_cell(count))]
