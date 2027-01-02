from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.items import Item
from openra_env.models import OpenRAObservation


class Want:
    def __init__(self, item: Item, count: int = 1, after: "Goal | None" = None):
        self.item = item
        self.count = count
        self.after = after

    def met(self, obs: OpenRAObservation) -> bool:
        return self.item.owned(obs) >= self.count

    def underway(self, obs: OpenRAObservation) -> bool:
        return self.item.owned(obs) + self.item.queued(obs) >= self.count

    def workable(self, obs: OpenRAObservation) -> bool:
        return (self.after is None or self.after.achieved(obs)) and self.item.available(obs)


class Goal(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def achieved(self, obs: OpenRAObservation) -> bool:
        ...

    @abstractmethod
    def wants(self, obs: OpenRAObservation) -> list[Want]:
        ...

    def next_wants(self, obs: OpenRAObservation) -> list[Want]:
        first_per_lane: dict[str, Want] = {}
        for want in self.wants(obs):
            if want.item.lane not in first_per_lane and not want.underway(obs):
                first_per_lane[want.item.lane] = want
        return [want for want in first_per_lane.values() if want.workable(obs)]
