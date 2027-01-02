import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.map_view import distance
from openra_env.bots.goal_bot.military import MilitaryGoal, cell_of
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, CommandModel, OpenRAObservation

logger = logging.getLogger(__name__)


class Scout(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, intel: Intel, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.intel = intel
        self.target: tuple[int, int] | None = None

    def achieved(self, obs: OpenRAObservation) -> bool:
        return self.intel.enemies_located()

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        members = self.squad.members(obs)
        if not members:
            return []
        unexplored = [spawn for spawn in self.intel.enemy_spawns if not self.intel.view.explored(spawn)]
        if not unexplored:
            return []
        target = min(unexplored, key=lambda spawn: distance(spawn, cell_of(members[0])))
        retarget = target != self.target
        if retarget:
            logger.info(f"{self.name}: Scouting start position at={target} unexplored={len(unexplored)} tick={obs.tick}")
            self.target = target
        commands = []
        for scout in members:
            if retarget or scout.is_idle:
                commands += self.order(obs, scout, CommandModel(action=ActionType.MOVE, actor_id=scout.actor_id, target_x=target[0], target_y=target[1]))
        return commands
