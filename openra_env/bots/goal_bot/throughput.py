import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

SPARE_CASH = 2000
SURPLUS_TICKS = 750
MOST_FACTORIES = 4
MOST_BARRACKS = 3


class Throughput(Goal):
    def __init__(self, name: str, factories: Sites, barracks: Sites, after: Goal | None = None):
        super().__init__(name, after)
        self.factories = factories
        self.barracks = barracks
        self.targets = {factories.item.name: 1, barracks.item.name: 1}
        self.surplus_since = -1

    def observe(self, obs: OpenRAObservation):
        spare = obs.economy.cash + obs.economy.ore
        if spare < SPARE_CASH:
            self.surplus_since = -1
            return
        if self.surplus_since < 0:
            self.surplus_since = obs.tick
        if obs.tick - self.surplus_since < SURPLUS_TICKS or not self.achieved(obs):
            return
        grow = self.next_producer()
        if grow is None:
            return
        self.targets[grow.item.name] += 1
        self.surplus_since = obs.tick
        logger.info(f"{self.name}: Money piling up spare={spare} for={SURPLUS_TICKS}, adding {grow.item.name} target={self.targets[grow.item.name]} tick={obs.tick}")

    def next_producer(self) -> Sites | None:
        factories, barracks = self.targets[self.factories.item.name], self.targets[self.barracks.item.name]
        if factories < MOST_FACTORIES and (factories <= barracks or barracks >= MOST_BARRACKS):
            return self.factories
        if barracks < MOST_BARRACKS:
            return self.barracks
        return None

    def achieved(self, obs: OpenRAObservation) -> bool:
        return all(sites.item.owned(obs) >= self.targets[sites.item.name] for sites in (self.factories, self.barracks))

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [Want(sites.item, self.targets[sites.item.name], at=sites.want_cell(self.targets[sites.item.name])) for sites in (self.factories, self.barracks)]
