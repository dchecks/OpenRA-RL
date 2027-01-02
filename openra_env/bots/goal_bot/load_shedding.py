import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import POWER
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.bots.goal_bot.tactics import AIRCRAFT
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation

logger = logging.getLogger(__name__)

RADAR = ("dome",)
AIR_DEFENCES = ("agun", "sam")
BASE_DEFENCES = ("tsla", "gun", "ftur", "pbox", "hbox")
RESTORE_MARGIN = 10


class LoadShedding(Goal):
    def __init__(self, name: str, intel: Intel, after: Goal | None = None):
        super().__init__(name, after)
        self.intel = intel
        self.pacer = Pacer()
        self.shed: list[int] = []

    def achieved(self, obs: OpenRAObservation) -> bool:
        return obs.economy.power_provided >= obs.economy.power_drained and not self.shed

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return []

    def sheddable(self, obs: OpenRAObservation) -> list[tuple[str, ...]]:
        aircraft_seen = any(unit.type in AIRCRAFT for unit in self.intel.enemy_units.values())
        under_attack = bool(self.intel.attacked_buildings(obs))
        return [RADAR] + ([] if aircraft_seen else [AIR_DEFENCES]) + ([] if under_attack else [BASE_DEFENCES])

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        standing = {building.actor_id: building for building in obs.buildings}
        self.shed = [actor_id for actor_id in self.shed if actor_id in standing]
        surplus = obs.economy.power_provided - obs.economy.power_drained
        allowed = {kind for group in self.sheddable(obs) for kind in group}
        if surplus < 0:
            return self.shed_one(obs, standing, surplus)
        for actor_id in reversed(self.shed):
            building = standing[actor_id]
            if building.type not in allowed or surplus + POWER.get(building.type, 0) >= RESTORE_MARGIN:
                return self.toggle(obs, building, "Powering up", surplus)
        return []

    def shed_one(self, obs: OpenRAObservation, standing: dict[int, BuildingInfoModel], surplus: int) -> list[CommandModel]:
        for group in self.sheddable(obs):
            for building in standing.values():
                if building.type in group and building.actor_id not in self.shed and building.is_powered:
                    return self.toggle(obs, building, "Powering down", surplus)
        return []

    def toggle(self, obs: OpenRAObservation, building: BuildingInfoModel, action: str, surplus: int) -> list[CommandModel]:
        if not self.pacer.ready(building.actor_id, obs.tick):
            return []
        self.pacer.hold(building.actor_id, obs.tick)
        if building.actor_id in self.shed:
            self.shed.remove(building.actor_id)
        else:
            self.shed.append(building.actor_id)
        logger.info(f"{building.actor_id}: {action} {building.type} surplus={surplus} shed={len(self.shed)} tick={obs.tick}")
        return [CommandModel(action=ActionType.POWER_DOWN, actor_id=building.actor_id)]
