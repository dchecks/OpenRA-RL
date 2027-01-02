import logging
import math

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.map_view import Area, distance
from openra_env.bots.goal_bot.military import MilitaryGoal, cell_of
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import AIR_DEFENDERS, AIRCRAFT, GROUP_RADIUS, WDIST_PER_CELL, Battlefield, Errands, Group, callable_to
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

DEFEND_RADIUS = 8
GUARD_DISTANCE = 3
THREAT_MARGIN = 1.5
SEARCH_DISTANCE = 8
CALM = "calm"
ENGAGING = "engaging"
HUNTING = "hunting"


class Defend(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, area: Area, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.area = area
        self.state = CALM
        self.joined: set[int] = set()
        self.called: list[UnitInfoModel] = []
        self.lent: set[int] = set()
        self.errands = Errands(self.pacer)

    def achieved(self, obs: OpenRAObservation) -> bool:
        return False

    def observe(self, obs: OpenRAObservation):
        super().observe(obs)
        self.lent = set()

    def covers(self, cell: tuple[int, int]) -> bool:
        return self.area.distance_to(cell) <= self.area.radius + DEFEND_RADIUS

    def threats(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        guarded = [cell for cell in [(building.cell_x, building.cell_y) for building in obs.buildings] + [cell_of(unit) for unit in obs.units] if self.covers(cell)]
        return [enemy for enemy in obs.visible_enemies if self.covers(cell_of(enemy)) or any(distance(cell_of(enemy), cell) <= enemy.attack_range / WDIST_PER_CELL + THREAT_MARGIN for cell in guarded)]

    def alarm(self, obs: OpenRAObservation) -> bool:
        return bool(self.threats(obs))

    def hunt(self, obs: OpenRAObservation, group: Group) -> tuple[int, int] | None:
        return None

    def turn_out(self, obs: OpenRAObservation, goals: list[Goal]):
        called = []
        if self.alarm(obs):
            for goal in goals:
                if goal is not self:
                    called += goal.spare(obs, self.area)
        if {unit.actor_id for unit in called} != {unit.actor_id for unit in self.called}:
            logger.info(f"{self.name}: Turned out units={sorted(f'{unit.type}:{unit.actor_id}' for unit in called)} area={self.area.center} tick={obs.tick}")
        self.called = called

    def spare(self, obs: OpenRAObservation, area: Area) -> list[UnitInfoModel]:
        if self.alarm(obs):
            return []
        spared = [member for member in callable_to(area, self.squad.members(obs)) if member.actor_id not in self.lent]
        self.lent |= {member.actor_id for member in spared}
        self.errands.forget(self.lent)
        return spared

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        members = [member for member in self.squad.members(obs) if member.actor_id not in self.lent] + self.called
        threats = self.threats(obs)
        state = ENGAGING if threats else HUNTING if self.alarm(obs) else CALM
        if state != self.state:
            self.state = state
            logger.info(f"{self.name}: State {state} threats={sorted(enemy.type for enemy in threats)} area={self.area.center} squad={len(members)} called={len(self.called)} tick={obs.tick}")
        if state == CALM:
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
        search = None if threats else self.hunt(obs, Group([member for member in members if member.actor_id in self.joined]))
        commands = []
        for member in members:
            if member.actor_id in self.joined and search is not None:
                commands += self.search(obs, member, search)
            elif member.actor_id in self.joined:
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

    def search(self, obs: OpenRAObservation, member: UnitInfoModel, cell: tuple[int, int]) -> list[CommandModel]:
        errand = f"hunt {cell}"
        if not self.errands.due(obs, member, errand, distance(cell_of(member), cell) <= GUARD_DISTANCE):
            return []
        return self.errands.send(obs, member, errand, CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=cell[0], target_y=cell[1]))

    def hold_post(self, obs: OpenRAObservation, member: UnitInfoModel) -> list[CommandModel]:
        post = self.area.center
        if self.area.distance_to(cell_of(member)) <= GUARD_DISTANCE or not self.errands.due(obs, member, "post", False):
            return []
        return self.errands.send(obs, member, "post", CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=post[0], target_y=post[1]))


class Garrison(Defend):
    def __init__(self, name: str, squad: Squad, area: Area, intel: Intel, after: Goal | None = None):
        super().__init__(name, squad, area, after)
        self.intel = intel
        self.searched = 0
        self.search_cell: tuple[int, int] | None = None

    def shelled(self, obs: OpenRAObservation) -> list[BuildingInfoModel]:
        return [building for building in self.intel.attacked_buildings(obs) if self.covers((building.cell_x, building.cell_y))]

    def alarm(self, obs: OpenRAObservation) -> bool:
        return super().alarm(obs) or bool(self.shelled(obs))

    def hunt(self, obs: OpenRAObservation, group: Group) -> tuple[int, int] | None:
        shelled = self.shelled(obs)
        if not shelled or not group.members:
            return None
        latest = max(shelled, key=lambda building: self.intel.hit_at[building.actor_id])
        if latest.actor_id != self.searched:
            self.searched = latest.actor_id
            self.search_cell = self.beyond(obs, group, latest)
            logger.info(f"{self.name}: Hit by an unseen attacker {latest.type} id={latest.actor_id} at={(latest.cell_x, latest.cell_y)} searching at={self.search_cell} tick={obs.tick}")
        return self.search_cell

    def beyond(self, obs: OpenRAObservation, group: Group, building: BuildingInfoModel) -> tuple[int, int]:
        dx, dy = building.cell_x - self.area.center[0], building.cell_y - self.area.center[1]
        length = math.hypot(dx, dy) or 1.0
        point = (round(building.cell_x + dx / length * SEARCH_DISTANCE), round(building.cell_y + dy / length * SEARCH_DISTANCE))
        return Battlefield(self.intel, obs).router(group.anchor()).nearest(point)
