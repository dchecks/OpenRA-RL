from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.army import ArmySquad
from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.capacity import Capacity
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.economy import Economy
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.headroom import Power, Storage
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BARRACKS, BATTLE_TANK, CONSTRUCTION_YARD, ORE_REFINERY, POWER_PLANT, RADAR_DOME, RIFLEMAN, SERVICE_DEPOT, SILO, TECH_CENTER, WAR_FACTORY
from openra_env.bots.goal_bot.layout import BaseDesign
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
        plants, refineries, barracks, factories, depots, domes, tech_centers, silos = (Sites(design, item) for item in (POWER_PLANT, ORE_REFINERY, BARRACKS, WAR_FACTORY, SERVICE_DEPOT, RADAR_DOME, TECH_CENTER, SILO))
        base = BuildOrder("base", [Want(CONSTRUCTION_YARD)] + [Want(sites.item, at=sites.want_cell(1)) for sites in (plants, refineries, barracks, factories)])
        tech = BuildOrder("tech", [Want(sites.item, at=sites.want_cell(1)) for sites in (depots, domes, tech_centers)], after=base)
        planned = (BARRACKS, WAR_FACTORY, SERVICE_DEPOT, RADAR_DOME, TECH_CENTER)
        power = Power("power", 30, plants, after=base)
        storage = Storage("storage", silos, after=base)
        scout = Scout("scout", Squad({RIFLEMAN: 1}), intel)
        guard_ore = Defend("guard_ore", ArmySquad(intel, 4, planned), intel.ore_patches[0])
        economy = Economy("economy", 4000, intel, refineries, after=base)
        tank_capacity = Capacity("tank_capacity", factories, BATTLE_TANK, 2, after=tech)
        strike = Attack("strike", ArmySquad(intel, 8, planned), [WAR_FACTORY, BARRACKS, CONSTRUCTION_YARD], intel, after=tech)
        return [base, power, storage, tech, scout, guard_ore, economy, tank_capacity, strike]
