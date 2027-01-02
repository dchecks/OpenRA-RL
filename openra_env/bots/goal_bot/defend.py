import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.map_view import Area, distance
from openra_env.bots.goal_bot.military import MilitaryGoal, cell_of
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import AIR_DEFENDERS, AIRCRAFT, GROUP_RADIUS, Errands, Group, callable_to
from openra_env.models import ActionType, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

DEFEND_RADIUS = 8
GUARD_DISTANCE = 3


class Defend(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, area: Area, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.area = area
        self.engaged = False
        self.joined: set[int] = set()
        self.called: list[UnitInfoModel] = []
        self.lent: set[int] = set()
        self.errands = Errands(self.pacer)

    def achieved(self, obs: OpenRAObservation) -> bool:
        return False

    def observe(self, obs: OpenRAObservation):
        super().observe(obs)
        self.lent = set()

    def threats(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        reach = self.area.radius + DEFEND_RADIUS
        return [enemy for enemy in obs.visible_enemies if self.area.distance_to(cell_of(enemy)) <= reach]

    def turn_out(self, obs: OpenRAObservation, goals: list[Goal]):
        called = []
        if self.threats(obs):
            for goal in goals:
                if goal is not self:
                    called += goal.spare(obs, self.area)
        if {unit.actor_id for unit in called} != {unit.actor_id for unit in self.called}:
            logger.info(f"{self.name}: Turned out units={sorted(f'{unit.type}:{unit.actor_id}' for unit in called)} area={self.area.center} tick={obs.tick}")
        self.called = called

    def spare(self, obs: OpenRAObservation, area: Area) -> list[UnitInfoModel]:
        if self.threats(obs):
            return []
        spared = [member for member in callable_to(area, self.squad.members(obs)) if member.actor_id not in self.lent]
        self.lent |= {member.actor_id for member in spared}
        self.errands.forget(self.lent)
        return spared

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        members = [member for member in self.squad.members(obs) if member.actor_id not in self.lent] + self.called
        threats = self.threats(obs)
        if bool(threats) != self.engaged:
            self.engaged = bool(threats)
            logger.info(f"{self.name}: {'Engaging' if threats else 'Area clear, returning'} threats={sorted(enemy.type for enemy in threats)} area={self.area.center} squad={len(members)} called={len(self.called)} tick={obs.tick}")
        if not threats:
            self.joined = {member.actor_id for member in members if self.area.distance_to(cell_of(member)) <= GUARD_DISTANCE}
            return [command for member in members for command in self.hold_post(obs, member)]
        return self.engage(obs, members, threats)

    def engage(self, obs: OpenRAObservation, members: list[UnitInfoModel], threats: list[UnitInfoModel]) -> list[CommandModel]:
        self.joined &= {member.actor_id for member in members}
        group = Group([member for member in members if member.actor_id in self.joined])
        rally = group.anchor() if group.members else self.area.center
        for member in members:
            if member.actor_id not in self.joined and distance(cell_of(member), rally) <= GROUP_RADIUS:
                self.joined.add(member.actor_id)
                logger.info(f"{self.name}: Joined the defence {member.type} id={member.actor_id} at={cell_of(member)} group={len(self.joined)} tick={obs.tick}")
        air = [enemy for enemy in threats if enemy.type in AIRCRAFT]
        ground = [enemy for enemy in threats if enemy.type not in AIRCRAFT]
        commands = []
        for member in members:
            if member.actor_id in self.joined:
                commands += self.fight(obs, member, air if member.type in AIR_DEFENDERS and air else ground)
            elif rally == self.area.center:
                commands += self.hold_post(obs, member)
            elif self.errands.due(obs, member, "join", distance(cell_of(member), rally) <= GROUP_RADIUS):
                commands += self.errands.send(obs, member, "join", CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=rally[0], target_y=rally[1]))
        return commands

    def fight(self, obs: OpenRAObservation, member: UnitInfoModel, targets: list[UnitInfoModel]) -> list[CommandModel]:
        if not targets:
            return self.hold_post(obs, member)
        target = min(targets, key=lambda enemy: self.area.distance_to(cell_of(enemy)))
        errand = f"engage {target.actor_id}"
        if not self.errands.due(obs, member, errand, False):
            return []
        return self.errands.send(obs, member, errand, CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=target.cell_x, target_y=target.cell_y))

    def hold_post(self, obs: OpenRAObservation, member: UnitInfoModel) -> list[CommandModel]:
        post = self.area.center
        if self.area.distance_to(cell_of(member)) <= GUARD_DISTANCE or not self.errands.due(obs, member, "post", False):
            return []
        return self.errands.send(obs, member, "post", CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=post[0], target_y=post[1]))
