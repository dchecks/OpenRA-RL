import logging
import math

from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.map_view import NEIGHBOURS, distance
from openra_env.bots.goal_bot.military import cell_of
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.bots.goal_bot.routing import Router
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

WDIST_PER_CELL = 1024
DEFENCE_RANGES = {"tsla": 7.0, "gun": 6.5, "pbox": 6.0, "hbox": 6.0, "ftur": 5.0}
SAFETY_MARGIN = 1.5
THREAT_COST = 5000
BUILDING_CELLS = ((0, 0),) + NEIGHBOURS
GROUP_RADIUS = 4
LONGEST_LEG = 10
RALLY_DISTANCE = 10
SWEEP_REACH = 4.0


class ThreatMap:
    def __init__(self, defences: list[BuildingInfoModel]):
        self.defences = defences
        self.cover: dict[tuple[int, int], list[BuildingInfoModel]] = {}
        for defence in defences:
            for cell in disc((defence.cell_x, defence.cell_y), DEFENCE_RANGES[defence.type] + SAFETY_MARGIN):
                self.cover.setdefault(cell, []).append(defence)

    def covering(self, cell: tuple[int, int]) -> list[BuildingInfoModel]:
        return self.cover.get(cell, [])

    def against(self, cell: tuple[int, int], objective: "Objective") -> list[BuildingInfoModel]:
        return [defence for defence in self.covering(cell) if defence.actor_id != objective.actor_id]

    def penalty(self, cell: tuple[int, int]) -> int:
        return THREAT_COST * len(self.covering(cell))

    def along(self, path: list[tuple[int, int]]) -> list[BuildingInfoModel]:
        found: dict[int, BuildingInfoModel] = {}
        for cell in path:
            for defence in self.covering(cell):
                found.setdefault(defence.actor_id, defence)
        return list(found.values())


class Objective:
    def __init__(self, cell: tuple[int, int], reach: float, actor_id: int = 0):
        self.cell = cell
        self.reach = reach
        self.actor_id = actor_id

    def same(self, other: "Objective | None") -> bool:
        return other is not None and (other.cell, other.actor_id) == (self.cell, self.actor_id)


class Plan:
    def __init__(self, objective: Objective, path: list[tuple[int, int]], router: Router, threats: ThreatMap):
        self.objective = objective
        self.assault = path[-1]
        staging = max((index for index, cell in enumerate(path) if not threats.covering(cell)), default=0)
        self.staging = path[staging]
        self.legs = router.waypoints(path[:staging + 1], LONGEST_LEG)
        if staging < len(path) - 1:
            self.legs.append(self.assault)
        exposure = len(threats.against(self.assault, objective))
        cells = [cell for cell in disc(objective.cell, objective.reach) if router.reaches(cell) and len(threats.against(cell, objective)) <= exposure]
        self.closing = min(cells, key=lambda cell: distance(cell, objective.cell))


class Battlefield:
    def __init__(self, intel: Intel, obs: OpenRAObservation):
        self.view = intel.view
        buildings = list(intel.enemy_buildings.values()) + obs.buildings
        self.blocked = {(building.cell_x + dx, building.cell_y + dy) for building in buildings for dx, dy in BUILDING_CELLS}
        self.threats = ThreatMap([building for building in intel.enemy_buildings.values() if building.type in DEFENCE_RANGES])

    def router(self, source: tuple[int, int]) -> Router:
        return Router(self.view, source, self.blocked, self.threats.penalty)

    def rally(self, start: tuple[int, int], toward: tuple[int, int]) -> tuple[int, int]:
        router = self.router(start)
        path = router.path(router.nearest(toward))
        return path[min(RALLY_DISTANCE, len(path) // 2)]

    def plan(self, start: tuple[int, int], objective: Objective, reach: float) -> Plan | None:
        router = self.router(start)
        current, plan, chain = objective, None, set()
        while True:
            assault = self.assault_cell(router, current)
            if assault is None:
                return plan
            path = router.path(assault)
            plan = Plan(current, path, router, self.threats)
            chain.add(current.actor_id)
            blockers = [defence for defence in self.threats.along(path) if defence.actor_id not in chain]
            if not blockers:
                return plan
            weakest = min(blockers, key=lambda defence: (defence.hp_percent, distance((defence.cell_x, defence.cell_y), start)))
            current = Objective((weakest.cell_x, weakest.cell_y), reach, weakest.actor_id)

    def assault_cell(self, router: Router, objective: Objective) -> tuple[int, int] | None:
        cells = [cell for cell in disc(objective.cell, objective.reach) if router.reaches(cell)]
        return min(cells, key=lambda cell: (len(self.threats.against(cell, objective)), sum(defence.hp_percent for defence in self.threats.against(cell, objective)), router.costs[cell]), default=None)


class Group:
    def __init__(self, members: list[UnitInfoModel]):
        self.members = members

    def anchor(self) -> tuple[int, int]:
        center = (sum(member.cell_x for member in self.members) / len(self.members), sum(member.cell_y for member in self.members) / len(self.members))
        return cell_of(min(self.members, key=lambda member: distance(cell_of(member), center)))

    def strength(self) -> float:
        return sum(member.hp_percent for member in self.members)

    def reach(self) -> float:
        return min((member.attack_range for member in self.members if member.attack_range > 0), default=0) / WDIST_PER_CELL

    def around(self, cell: tuple[int, int]) -> bool:
        return all(distance(cell_of(member), cell) <= GROUP_RADIUS for member in self.members)


class Wave:
    def __init__(self, name: str, squad: Squad, intel: Intel, pacer: Pacer, muster: tuple[int, int] | None):
        self.name = name
        self.squad = squad
        self.intel = intel
        self.pacer = pacer
        self.muster = muster
        self.retreat: Router | None = None
        self.launched = False
        self.fallen = False
        self.strength = 0.0
        self.planned: Objective | None = None
        self.plan: Plan | None = None
        self.plans = 0
        self.leg = 0
        self.errands: dict[int, str] = {}

    def orders(self, obs: OpenRAObservation, objective: Objective) -> list[CommandModel]:
        members = self.squad.members(obs)
        group = Group(members)
        if not self.launched:
            if self.fallen or not group.around(self.muster):
                return self.regroup(obs, members)
            self.launch(obs, group)
        if group.strength() < self.strength / 2:
            self.fall_back(obs, group)
            return self.regroup(obs, members)
        if not objective.same(self.planned):
            self.replan(obs, group, objective)
        if self.plan is None:
            return []
        return self.advance(obs, group)

    def arrived(self, objective: Objective) -> bool:
        return self.launched and self.plan is not None and self.plan.objective.same(objective) and self.leg == len(self.plan.legs)

    def stuck(self, objective: Objective) -> bool:
        return self.launched and objective.same(self.planned) and self.plan is None

    def reroute(self):
        self.planned = None
        self.retreat = None

    def absorb(self, obs: OpenRAObservation, other: "Wave"):
        self.squad.actor_ids |= other.squad.actor_ids
        self.fallen = False
        logger.info(f"{self.name}: Reinforced by {other.name} units={len(other.squad.actor_ids)} squad={len(self.squad.actor_ids)} at={self.muster} tick={obs.tick}")

    def launch(self, obs: OpenRAObservation, group: Group):
        self.launched = True
        self.strength = group.strength()
        self.planned = None
        logger.info(f"{self.name}: Launching from={self.muster} squad={len(group.members)} strength={self.strength:.1f} tick={obs.tick}")

    def fall_back(self, obs: OpenRAObservation, group: Group):
        logger.info(f"{self.name}: Falling back strength={group.strength():.1f} launched_with={self.strength:.1f} squad={len(group.members)} to={self.muster} tick={obs.tick}")
        self.launched = False
        self.fallen = True
        self.planned = None
        self.plan = None

    def replan(self, obs: OpenRAObservation, group: Group, objective: Objective):
        start = group.anchor()
        self.planned = objective
        self.plan = Battlefield(self.intel, obs).plan(start, objective, group.reach())
        self.plans += 1
        self.leg = 0
        if self.plan is None:
            logger.info(f"{self.name}: No reachable position objective={objective.cell} id={objective.actor_id} reach={objective.reach:.1f} from={start} tick={obs.tick}")
            return
        plan = self.plan
        if plan.objective is not objective:
            defence = self.intel.enemy_buildings[plan.objective.actor_id]
            logger.info(f"{self.name}: Clearing defence first {defence.type} id={defence.actor_id} at={plan.objective.cell} covering approach to={objective.cell} tick={obs.tick}")
        logger.info(f"{self.name}: Route objective={plan.objective.cell} id={plan.objective.actor_id} from={start} legs={plan.legs} staging={plan.staging} assault={plan.assault} tick={obs.tick}")

    def advance(self, obs: OpenRAObservation, group: Group) -> list[CommandModel]:
        plan = self.plan
        if self.leg < len(plan.legs) and group.around(plan.legs[self.leg]):
            reached = plan.legs[self.leg]
            self.leg += 1
            logger.info(f"{self.name}: Leg reached at={reached} leg={self.leg}/{len(plan.legs)} squad={len(group.members)} tick={obs.tick}")
            if reached == plan.staging:
                self.muster = reached
                self.retreat = None
                logger.info(f"{self.name}: Staged at={reached} objective={plan.objective.cell} id={plan.objective.actor_id} tick={obs.tick}")
            if self.leg == len(plan.legs):
                logger.info(f"{self.name}: Assaulting id={plan.objective.actor_id} at={plan.objective.cell} from={plan.assault} squad={len(group.members)} tick={obs.tick}")
        if self.leg == len(plan.legs):
            return self.assault(obs, group)
        waypoint = plan.legs[self.leg]
        errand = f"leg {self.plans}.{self.leg}"
        commands = []
        for member in group.members:
            if self.due(obs, member, errand, distance(cell_of(member), waypoint) <= GROUP_RADIUS):
                commands += self.send(obs, member, errand, CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=waypoint[0], target_y=waypoint[1]))
        return commands

    def assault(self, obs: OpenRAObservation, group: Group) -> list[CommandModel]:
        objective = self.plan.objective
        if objective.actor_id == 0:
            return []
        visible = any(building.actor_id == objective.actor_id for building in obs.visible_enemy_buildings)
        closing = self.plan.closing
        commands = []
        for member in group.members:
            if visible:
                command = CommandModel(action=ActionType.ATTACK, actor_id=member.actor_id, target_actor_id=objective.actor_id)
            else:
                command = CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=closing[0], target_y=closing[1])
            errand = f"{command.action.value} {objective.actor_id}"
            if self.due(obs, member, errand, False):
                commands += self.send(obs, member, errand, command)
        return commands

    def regroup(self, obs: OpenRAObservation, members: list[UnitInfoModel]) -> list[CommandModel]:
        errand = f"muster {self.muster}"
        commands = []
        for member in members:
            cell = cell_of(member)
            if not self.due(obs, member, errand, distance(cell, self.muster) <= GROUP_RADIUS):
                continue
            step = self.toward_muster(obs, cell)
            if step is not None:
                commands += self.send(obs, member, errand, CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=step[0], target_y=step[1]))
        return commands

    def toward_muster(self, obs: OpenRAObservation, cell: tuple[int, int]) -> tuple[int, int] | None:
        if self.retreat is None:
            self.retreat = Battlefield(self.intel, obs).router(self.muster)
        entry = self.retreat.entry(cell)
        if entry is None:
            return None
        return next(iter(self.retreat.waypoints(self.retreat.path(entry)[::-1], LONGEST_LEG)), self.muster)

    def due(self, obs: OpenRAObservation, member: UnitInfoModel, errand: str, arrived: bool) -> bool:
        return self.pacer.ready(member.actor_id, obs.tick) and (self.errands.get(member.actor_id) != errand or (member.is_idle and not arrived))

    def send(self, obs: OpenRAObservation, member: UnitInfoModel, errand: str, command: CommandModel) -> list[CommandModel]:
        self.errands[member.actor_id] = errand
        self.pacer.hold(member.actor_id, obs.tick)
        return [command]


def disc(center: tuple[int, int], radius: float) -> list[tuple[int, int]]:
    span = math.ceil(radius)
    return [(center[0] + dx, center[1] + dy) for dy in range(-span, span + 1) for dx in range(-span, span + 1) if math.hypot(dx, dy) <= radius]
