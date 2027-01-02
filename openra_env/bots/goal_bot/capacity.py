import logging
import math

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.items import Unit
from openra_env.bots.goal_bot.pacer import TICKS_PER_MINUTE
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)


class Capacity(Goal):
    def __init__(self, name: str, producers: Sites, item: Unit, per_minute: int, after: Goal | None = None):
        super().__init__(name, after)
        self.producers = producers
        self.item = item
        self.per_minute = per_minute
        self.build_ticks = 0

    def observe(self, obs: OpenRAObservation):
        for entry in obs.production:
            if entry.item in self.item.types and 0 < entry.progress < 1:
                build_ticks = round(entry.remaining_ticks / (1 - entry.progress))
                if build_ticks != self.build_ticks:
                    self.build_ticks = build_ticks
                    logger.info(f"{self.name}: Measured {self.item.name} build_ticks={build_ticks} producers_needed={self.producers_needed()} tick={obs.tick}")

    def producers_needed(self) -> int:
        return max(1, math.ceil(self.per_minute * self.build_ticks / TICKS_PER_MINUTE))

    def achieved(self, obs: OpenRAObservation) -> bool:
        return self.build_ticks > 0 and self.producers.item.owned(obs) >= self.producers_needed()

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        needed = self.producers_needed()
        return [Want(self.producers.item, needed, at=self.producers.want_cell(needed))]
