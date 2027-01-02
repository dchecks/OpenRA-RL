import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.map_view import Area
from openra_env.bots.goal_bot.military import MilitaryGoal, cell_of
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, CommandModel, OpenRAObservation

logger = logging.getLogger(__name__)

DEFEND_RADIUS = 8
GUARD_DISTANCE = 3


class Defend(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, area: Area, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.area = area
        self.engaged = False

    def achieved(self, obs: OpenRAObservation) -> bool:
        return False

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        reach = self.area.radius + DEFEND_RADIUS
        threats = [enemy for enemy in obs.visible_enemies if self.area.distance_to(cell_of(enemy)) <= reach]
        members = self.squad.members(obs)
        if bool(threats) != self.engaged:
            self.engaged = bool(threats)
            logger.info(f"{self.name}: {'Engaging' if threats else 'Area clear, returning'} threats={sorted(enemy.type for enemy in threats)} area={self.area.center} squad={len(members)} tick={obs.tick}")
        commands = []
        if threats:
            target = cell_of(min(threats, key=lambda enemy: self.area.distance_to(cell_of(enemy))))
            for member in members:
                commands += self.order(obs, member, CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=target[0], target_y=target[1]))
            return commands
        post = self.area.center
        for member in members:
            if member.is_idle and self.area.distance_to(cell_of(member)) > GUARD_DISTANCE:
                commands += self.order(obs, member, CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=post[0], target_y=post[1]))
        return commands
