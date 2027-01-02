import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import HARVESTER, ORE_REFINERY
from openra_env.bots.goal_bot.pacer import TICKS_PER_MINUTE
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

HARVESTERS_PER_REFINERY = 2
HOLD_FRACTION = 0.8


class Economy(Goal):
    def __init__(self, name: str, income_per_minute: int, intel: Intel, refinery_sites: Sites, after: Goal | None = None):
        super().__init__(name, after)
        self.income_per_minute = income_per_minute
        self.intel = intel
        self.refinery_sites = refinery_sites
        self.refineries = 0
        self.settled_tick = 0
        self.short = False
        self.met = False

    def observe(self, obs: OpenRAObservation):
        refineries = ORE_REFINERY.owned(obs)
        if refineries != self.refineries:
            self.refineries = refineries
            self.settled_tick = obs.tick + TICKS_PER_MINUTE
            logger.debug(f"{self.name}: Refineries changed count={refineries}, measuring income again from tick={self.settled_tick}")
        income = self.intel.income_per_minute()
        if income is not None:
            self.met = income >= self.income_per_minute * (HOLD_FRACTION if self.met else 1)
        harvesters = HARVESTER.owned(obs)
        short = harvesters >= HARVESTERS_PER_REFINERY * max(refineries, 1) and obs.tick >= self.settled_tick and income is not None and not self.met and self.refinery_sites.want_cell(refineries + 1) is not None
        if short != self.short:
            self.short = short
            logger.info(f"{self.name}: Refinery {'wanted' if short else 'not wanted'} income={income} target={self.income_per_minute} refineries={refineries} harvesters={harvesters} tick={obs.tick}")

    def achieved(self, obs: OpenRAObservation) -> bool:
        return self.met

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        refineries = max(self.refineries, 1)
        wants = [Want(ORE_REFINERY, refineries, at=self.refinery_sites.want_cell(refineries)), Want(HARVESTER, HARVESTERS_PER_REFINERY * refineries)]
        if self.short:
            wants.append(Want(ORE_REFINERY, refineries + 1, at=self.refinery_sites.want_cell(refineries + 1)))
        return wants
