import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import HARVESTER, ORE_REFINERY
from openra_env.bots.goal_bot.pacer import TICKS_PER_MINUTE
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

HARVESTERS_PER_REFINERY = 2


class Economy(Goal):
    def __init__(self, name: str, income_per_minute: int, intel: Intel, after: Goal | None = None):
        super().__init__(name, after)
        self.income_per_minute = income_per_minute
        self.intel = intel
        self.refineries = 0
        self.settled_tick = 0

    def observe(self, obs: OpenRAObservation):
        refineries = ORE_REFINERY.owned(obs)
        if refineries != self.refineries:
            self.refineries = refineries
            self.settled_tick = obs.tick + TICKS_PER_MINUTE
            logger.debug(f"{self.name}: Refineries changed count={refineries}, measuring income again from tick={self.settled_tick}")

    def achieved(self, obs: OpenRAObservation) -> bool:
        income = self.intel.income_per_minute()
        return income is not None and income >= self.income_per_minute

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        refineries = max(self.refineries, 1)
        harvesters = HARVESTERS_PER_REFINERY * refineries
        wants = [Want(ORE_REFINERY, refineries), Want(HARVESTER, harvesters)]
        income = self.intel.income_per_minute()
        if HARVESTER.owned(obs) >= harvesters and obs.tick >= self.settled_tick and income is not None and income < self.income_per_minute:
            wants.append(Want(ORE_REFINERY, refineries + 1))
        return wants
