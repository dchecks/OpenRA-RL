import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import Structure
from openra_env.bots.goal_bot.map_view import distance
from openra_env.bots.goal_bot.military import MilitaryGoal
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, CommandModel, OpenRAObservation

logger = logging.getLogger(__name__)


class Attack(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, target: Structure, intel: Intel, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.target = target
        self.intel = intel
        self.target_id = 0
        self.launched = False

    def achieved(self, obs: OpenRAObservation) -> bool:
        return self.target_id != 0 and self.target_id not in self.intel.enemy_buildings

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        members = self.squad.members(obs)
        if not members:
            self.launched = False
            return []
        if self.target_id == 0:
            self.lock_on(obs)
        objective = self.objective()
        if objective is None:
            return []
        if not self.launched:
            if len(members) < self.squad.size:
                return []
            self.launched = True
            logger.info(f"{self.name}: Launching target={self.target_id} objective={objective} squad={len(members)} tick={obs.tick}")
        visible = self.target_id != 0 and any(seen.actor_id == self.target_id for seen in obs.visible_enemy_buildings)
        commands = []
        for member in members:
            if not member.is_idle:
                continue
            if visible:
                command = CommandModel(action=ActionType.ATTACK, actor_id=member.actor_id, target_actor_id=self.target_id)
            else:
                command = CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=objective[0], target_y=objective[1])
            commands += self.order(obs, member, command)
        return commands

    def objective(self) -> tuple[int, int] | None:
        if self.target_id != 0:
            building = self.intel.enemy_buildings[self.target_id]
            return building.cell_x, building.cell_y
        return min(self.intel.enemy_bases.values(), key=lambda base: distance(base, self.intel.home), default=None)

    def lock_on(self, obs: OpenRAObservation):
        known = [building for building in self.intel.enemy_buildings.values() if building.type in self.target.types]
        if not known:
            return
        building = min(known, key=lambda candidate: distance((candidate.cell_x, candidate.cell_y), self.intel.home))
        self.target_id = building.actor_id
        logger.info(f"{self.name}: Target locked {building.type} id={building.actor_id} owner={building.owner} at={(building.cell_x, building.cell_y)} tick={obs.tick}")
