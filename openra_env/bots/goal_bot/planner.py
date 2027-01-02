from abc import ABC, abstractmethod

from openra_env.bots.goal_bot.air_defence import AirDefence
from openra_env.bots.goal_bot.army import ArmySquad
from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.capacity import Capacity
from openra_env.bots.goal_bot.defend import Defend, Garrison
from openra_env.bots.goal_bot.economy import Economy
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.headroom import Power, Storage
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import AIR_DEFENCE, BARRACKS, BASE_DEFENCE, BATTLE_TANK, BEST_POWER_PLANT, CONSTRUCTION_YARD, ORE_REFINERY, POWER_PLANT, RADAR_DOME, RIFLEMAN, SERVICE_DEPOT, SILO, TECH_CENTER, WAR_FACTORY
from openra_env.bots.goal_bot.layout import BaseDesign
from openra_env.bots.goal_bot.load_shedding import LoadShedding
from openra_env.bots.goal_bot.map_view import Area
from openra_env.bots.goal_bot.repairs import Repairs
from openra_env.bots.goal_bot.scout import Scout
from openra_env.bots.goal_bot.sites import Sites
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import OpenRAObservation


BASE_DEFENCES = 4
HOME_RADIUS = 12


class Planner(ABC):

    @abstractmethod
    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        ...


class ScriptedPlanner(Planner):

    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        design = BaseDesign(obs, intel)
        plants, refineries, barracks, factories, depots, domes, tech_centers, silos, defences, air_defences = (
            Sites(design, item) for item in (POWER_PLANT, ORE_REFINERY, BARRACKS, WAR_FACTORY, SERVICE_DEPOT, RADAR_DOME, TECH_CENTER, SILO, BASE_DEFENCE, AIR_DEFENCE))
        base = BuildOrder("base", [Want(CONSTRUCTION_YARD)] + [Want(sites.item, at=sites.want_cell(1)) for sites in (plants, refineries, barracks, factories)])
        tech = BuildOrder("tech", [Want(sites.item, at=sites.want_cell(1)) for sites in (domes, depots, tech_centers)], after=base)
        fortify = BuildOrder("fortify", [Want(BASE_DEFENCE, count, at=defences.want_cell(count)) for count in range(1, BASE_DEFENCES + 1)], after=base)
        planned = (BARRACKS, WAR_FACTORY, SERVICE_DEPOT, RADAR_DOME, TECH_CENTER)
        power = Power("power", 30, Sites(design, BEST_POWER_PLANT), intel, after=base)
        storage = Storage("storage", silos, after=base)
        repairs = Repairs("repairs", after=base)
        load_shedding = LoadShedding("load_shedding", intel, after=base)
        economy = Economy("economy", 4000, intel, refineries, after=base)
        guard_base = Garrison("guard_base", ArmySquad(intel, 6, planned), Area(intel.home, HOME_RADIUS), intel)
        air_defence = AirDefence("air_defence", air_defences, intel, after=base)
        scout = Scout("scout", Squad({RIFLEMAN: 1}), intel)
        outlying = [patch for patch in intel.ore_patches if patch.distance_to(intel.home) > HOME_RADIUS]
        guard_ore = [Defend("guard_ore", ArmySquad(intel, 4, planned), outlying[0])] if outlying else []
        tank_capacity = Capacity("tank_capacity", factories, BATTLE_TANK, 2, after=tech)
        strike = Attack("strike", ArmySquad(intel, 8, planned), [WAR_FACTORY, BARRACKS, CONSTRUCTION_YARD], intel, after=tech)
        return [base, power, load_shedding, repairs, storage, economy, guard_base, air_defence, scout, tech, fortify] + guard_ore + [tank_capacity, strike]
