from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.items import Item
from openra_env.bots.goal_bot.map_view import Area
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import CommandModel, OpenRAObservation, UnitInfoModel


class Want:
    def __init__(self, item: Item, count: int = 1, at: tuple[int, int] | None = None):
        self.item = item
        self.count = count
        self.at = at

    def met(self, obs: OpenRAObservation) -> bool:
        return self.item.owned(obs) >= self.count

    def underway(self, obs: OpenRAObservation) -> bool:
        return self.item.owned(obs) + self.item.queued(obs) >= self.count


class Goal(ABC):
    def __init__(self, name: str, after: "Goal | None" = None):
        self.name = name
        self.after = after

    @abstractmethod
    def achieved(self, obs: OpenRAObservation) -> bool:
        ...

    @abstractmethod
    def wants(self, obs: OpenRAObservation) -> list[Want]:
        ...

    def ready(self, obs: OpenRAObservation) -> bool:
        return self.after is None or self.after.achieved(obs)

    def observe(self, obs: OpenRAObservation):
        pass

    def squads(self) -> list[Squad]:
        return []

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        return []

    def turn_out(self, obs: OpenRAObservation, goals: list["Goal"]):
        pass

    def spare(self, obs: OpenRAObservation, area: Area) -> list[UnitInfoModel]:
        return []

    def next_wants(self, obs: OpenRAObservation) -> list[Want]:
        first_per_lane: dict[str, Want] = {}
        for want in self.wants(obs):
            if want.item.lane not in first_per_lane and not want.underway(obs):
                first_per_lane[want.item.lane] = want
        return [want for want in first_per_lane.values() if want.item.available(obs)]
