from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.capacity import Capacity
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.economy import Economy
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BARRACKS, CONSTRUCTION_YARD, ORE_REFINERY, POWER_PLANT, RIFLEMAN, WAR_FACTORY
from openra_env.bots.goal_bot.layout import BaseDesign
from openra_env.bots.goal_bot.power import Power
from openra_env.bots.goal_bot.scout import Scout
from openra_env.bots.goal_bot.sites import Sites
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import OpenRAObservation


class Planner(ABC):

    @abstractmethod
    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        ...


class ScriptedPlanner(Planner):

    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        design = BaseDesign(obs, intel)
        plants, refineries, barracks, factories = (Sites(design, item) for item in (POWER_PLANT, ORE_REFINERY, BARRACKS, WAR_FACTORY))
        base = BuildOrder("base", [Want(CONSTRUCTION_YARD)] + [Want(sites.item, at=sites.want_cell(1)) for sites in (plants, refineries, barracks, factories)])
        power = Power("power", 30, plants, after=base)
        economy = Economy("economy", 2000, intel, refineries, after=base)
        scout = Scout("scout", Squad({RIFLEMAN: 1}), intel)
        guard_ore = Defend("guard_ore", Squad({RIFLEMAN: 3}), intel.ore_patches[0])
        infantry_capacity = Capacity("infantry_capacity", barracks, RIFLEMAN, 30, after=base)
        strike = Attack("strike_war_factory", Squad({RIFLEMAN: 6}), WAR_FACTORY, intel)
        return [base, power, economy, scout, guard_ore, infantry_capacity, strike]
