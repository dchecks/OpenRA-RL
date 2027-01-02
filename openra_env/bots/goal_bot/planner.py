from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BARRACKS, CONSTRUCTION_YARD, HARVESTER, ORE_REFINERY, POWER_PLANT, RIFLEMAN, WAR_FACTORY
from openra_env.bots.goal_bot.scout import Scout
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import OpenRAObservation


class Planner(ABC):

    @abstractmethod
    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        ...


class ScriptedPlanner(Planner):

    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        base = BuildOrder("base", [Want(CONSTRUCTION_YARD), Want(POWER_PLANT), Want(ORE_REFINERY), Want(BARRACKS), Want(WAR_FACTORY)])
        economy = BuildOrder("economy", [Want(ORE_REFINERY), Want(HARVESTER, 4)])
        expansion = BuildOrder("expansion", [Want(POWER_PLANT, 2), Want(ORE_REFINERY, 2)], after=base)
        scout = Scout("scout", Squad(RIFLEMAN, 1), intel)
        guard_ore = Defend("guard_ore", Squad(RIFLEMAN, 3), intel.ore_patches[0])
        strike = Attack("strike_war_factory", Squad(RIFLEMAN, 6), WAR_FACTORY, intel)
        return [base, economy, expansion, scout, guard_ore, strike]
