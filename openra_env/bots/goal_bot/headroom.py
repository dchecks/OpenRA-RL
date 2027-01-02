from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import OpenRAObservation

STORAGE_FULL = 0.8


class Headroom(Goal):
    def __init__(self, name: str, sites: Sites, after: Goal | None = None):
        super().__init__(name, after)
        self.sites = sites

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        count = self.sites.item.owned(obs) + (0 if self.achieved(obs) else 1)
        return [Want(self.sites.item, count, at=self.sites.want_cell(count))]


class Power(Headroom):
    def __init__(self, name: str, margin: int, plants: Sites, after: Goal | None = None):
        super().__init__(name, plants, after)
        self.margin = margin

    def achieved(self, obs: OpenRAObservation) -> bool:
        surplus = obs.economy.power_provided - obs.economy.power_drained
        best_available = self.sites.item.types[0] in obs.available_production
        return surplus >= self.margin or (surplus >= 0 and not best_available)


class Storage(Headroom):
    def achieved(self, obs: OpenRAObservation) -> bool:
        return obs.economy.ore < obs.economy.resource_capacity * STORAGE_FULL
