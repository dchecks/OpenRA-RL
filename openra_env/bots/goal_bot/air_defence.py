import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.sites import Sites
from openra_env.bots.goal_bot.tactics import AIRCRAFT
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

AIR_DEFENCES = 3


class AirDefence(Goal):
    def __init__(self, name: str, sites: Sites, intel: Intel, after: Goal | None = None):
        super().__init__(name, after)
        self.sites = sites
        self.intel = intel
        self.threatened = False

    def observe(self, obs: OpenRAObservation):
        aircraft = sorted(unit.type for unit in self.intel.enemy_units.values() if unit.type in AIRCRAFT)
        if aircraft and not self.threatened:
            self.threatened = True
            logger.info(f"{self.name}: Enemy aircraft seen types={aircraft}, building air defences count={AIR_DEFENCES} tick={obs.tick}")

    def wanted(self) -> int:
        return AIR_DEFENCES if self.threatened else 0

    def achieved(self, obs: OpenRAObservation) -> bool:
        return self.sites.item.owned(obs) >= self.wanted()

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [Want(self.sites.item, count, at=self.sites.want_cell(count)) for count in range(1, self.wanted() + 1)]
