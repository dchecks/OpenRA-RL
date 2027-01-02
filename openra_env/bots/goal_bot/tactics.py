import logging
import math

from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.map_view import NEIGHBOURS, Area, distance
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
POST_STANDOFF = 12
SWEEP_REACH = 4.0
AIRCRAFT = ("badr", "mig", "yak", "tran", "heli", "hind", "u2", "mh60")
AIR_DEFENDERS = ("e3", "4tnk", "ftrk")
TURN_OUT_RANGE = 10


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
        self.path = path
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
        self.enemy = list(intel.enemy_buildings.values())
        self.blocked = {(building.cell_x + dx, building.cell_y + dy) for building in self.enemy + obs.buildings for dx, dy in BUILDING_CELLS}
        self.threats = ThreatMap([building for building in intel.enemy_buildings.values() if building.type in DEFENCE_RANGES])

    def router(self, source: tuple[int, int]) -> Router:
        return Router(self.view, source, self.blocked - {(source[0] + dx, source[1] + dy) for dx, dy in BUILDING_CELLS}, self.threats.penalty)

    def rally(self, start: tuple[int, int], toward: tuple[int, int]) -> tuple[int, int]:
        router = self.router(start)
        path = router.path(router.nearest(toward))
        return path[min(RALLY_DISTANCE, len(path) // 2)]

    def post(self, start: tuple[int, int], objective: Objective) -> tuple[int, int]:
        plan = self.plan(start, objective, objective.reach)
        if plan is None:
            return start
        spots = [(building.cell_x, building.cell_y) for building in self.enemy] + [objective.cell]
        safe = [cell for cell in plan.path if not self.threats.covering(cell) and all(distance(cell, spot) >= POST_STANDOFF for spot in spots)]
        return safe[-1] if safe else start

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


class Errands:
    def __init__(self, pacer: Pacer):
        self.pacer = pacer
        self.current: dict[int, str] = {}

    def due(self, obs: OpenRAObservation, member: UnitInfoModel, errand: str, arrived: bool) -> bool:
        return self.pacer.ready(member.actor_id, obs.tick) and (self.current.get(member.actor_id) != errand or (member.is_idle and not arrived))

    def send(self, obs: OpenRAObservation, member: UnitInfoModel, errand: str, command: CommandModel) -> list[CommandModel]:
        self.current[member.actor_id] = errand
        self.pacer.hold(member.actor_id, obs.tick)
        return [command]

    def forget(self, actor_ids: set[int]):
        for actor_id in actor_ids:
            self.current.pop(actor_id, None)


class Wave:
    def __init__(self, name: str, squad: Squad, intel: Intel, pacer: Pacer, muster: tuple[int, int] | None):
        self.name = name
        self.squad = squad
        self.intel = intel
        self.errands = Errands(pacer)
        self.muster = muster
        self.retreat: Router | None = None
        self.launched = False
        self.staged = False
        self.strength = 0.0
        self.planned: Objective | None = None
        self.plan: Plan | None = None
        self.plans = 0
        self.leg = 0
        self.progress: dict[int, int] = {}

    def group(self, obs: OpenRAObservation) -> Group:
        return Group(self.squad.members(obs))

    def gathered(self, obs: OpenRAObservation) -> bool:
        return self.group(obs).around(self.muster)

    def beaten(self, obs: OpenRAObservation) -> bool:
        return self.launched and self.group(obs).strength() < self.strength / 2

    def arrived(self, objective: Objective) -> bool:
        return self.launched and self.plan is not None and self.plan.objective.same(objective) and self.leg == len(self.plan.legs)

    def stuck(self, objective: Objective) -> bool:
        return self.launched and objective.same(self.planned) and self.plan is None

    def reroute(self):
        self.planned = None
        self.retreat = None

    def absorb(self, obs: OpenRAObservation, other: "Wave"):
        if self.launched:
            self.strength += other.group(obs).strength()
        self.squad.actor_ids |= other.squad.actor_ids
        logger.info(f"{self.name}: Joined by {other.name} units={len(other.squad.actor_ids)} squad={len(self.squad.actor_ids)} at={self.group(obs).anchor()} tick={obs.tick}")

    def station(self, muster: tuple[int, int]):
        if muster != self.muster:
            self.muster = muster
            self.retreat = None

    def hold(self, obs: OpenRAObservation, muster: tuple[int, int], excused: set[int]) -> list[CommandModel]:
        self.station(muster)
        self.launched = False
        self.staged = False
        self.planned = None
        self.plan = None
        return self.regroup(obs, [member for member in self.squad.members(obs) if member.actor_id not in excused])

    def go(self, obs: OpenRAObservation, objective: Objective) -> list[CommandModel]:
        group = self.group(obs)
        if not self.launched:
            self.launched = True
            self.strength = group.strength()
            logger.info(f"{self.name}: Launching from={self.muster} toward={objective.cell} id={objective.actor_id} squad={len(group.members)} strength={self.strength:.1f} tick={obs.tick}")
        if not objective.same(self.planned):
            self.replan(obs, group, objective)
        if self.plan is None:
            return []
        return self.advance(obs, group)

    def replan(self, obs: OpenRAObservation, group: Group, objective: Objective):
        start = group.anchor()
        self.planned = objective
        self.plan = Battlefield(self.intel, obs).plan(start, objective, group.reach())
        self.plans += 1
        self.leg = 0
        self.progress = {}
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
        if self.leg < len(plan.legs):
            self.track(obs, group)
        if self.leg == len(plan.legs):
            return self.assault(obs, group)
        commands = []
        for member in group.members:
            step = min(self.progress[member.actor_id] + 1, self.leg)
            waypoint = plan.legs[step]
            errand = f"leg {self.plans}.{step}"
            if self.errands.due(obs, member, errand, distance(cell_of(member), waypoint) <= GROUP_RADIUS):
                commands += self.errands.send(obs, member, errand, CommandModel(action=ActionType.ATTACK_MOVE, actor_id=member.actor_id, target_x=waypoint[0], target_y=waypoint[1]))
        return commands

    def track(self, obs: OpenRAObservation, group: Group):
        plan = self.plan
        for member in group.members:
            reached = self.progress.get(member.actor_id, self.leg - 1)
            if reached + 1 < len(plan.legs) and distance(cell_of(member), plan.legs[reached + 1]) <= GROUP_RADIUS:
                reached += 1
            self.progress[member.actor_id] = reached
        progress = [self.progress[member.actor_id] for member in group.members]
        waypoint = plan.legs[self.leg]
        slack = 0 if waypoint in (plan.staging, plan.assault) else 1
        if max(progress) < self.leg or min(progress) < self.leg - slack:
            return
        self.leg += 1
        logger.info(f"{self.name}: Leg reached at={waypoint} leg={self.leg}/{len(plan.legs)} squad={len(group.members)} behind={sum(1 for reached in progress if reached < self.leg - 1)} tick={obs.tick}")
        if waypoint == plan.staging and self.leg < len(plan.legs):
            logger.info(f"{self.name}: Staged at={waypoint} objective={plan.objective.cell} id={plan.objective.actor_id} tick={obs.tick}")
        if self.leg == len(plan.legs) and plan.objective.actor_id == 0:
            logger.info(f"{self.name}: Arrived near={plan.objective.cell} at={plan.assault} squad={len(group.members)} tick={obs.tick}")
        elif self.leg == len(plan.legs):
            logger.info(f"{self.name}: Assaulting id={plan.objective.actor_id} at={plan.objective.cell} from={plan.assault} squad={len(group.members)} tick={obs.tick}")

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
            if self.errands.due(obs, member, errand, False):
                commands += self.errands.send(obs, member, errand, command)
        return commands

    def regroup(self, obs: OpenRAObservation, members: list[UnitInfoModel]) -> list[CommandModel]:
        errand = f"muster {self.muster}"
        commands = []
        for member in members:
            cell = cell_of(member)
            if distance(cell, self.muster) <= GROUP_RADIUS or not self.errands.due(obs, member, errand, False):
                continue
            step = self.toward_muster(obs, cell)
            if step is not None:
                commands += self.errands.send(obs, member, errand, CommandModel(action=ActionType.MOVE, actor_id=member.actor_id, target_x=step[0], target_y=step[1]))
        return commands

    def toward_muster(self, obs: OpenRAObservation, cell: tuple[int, int]) -> tuple[int, int] | None:
        if self.retreat is None:
            self.retreat = Battlefield(self.intel, obs).router(self.muster)
        entry = self.retreat.entry(cell)
        if entry is None:
            return None
        return next(iter(self.retreat.waypoints(self.retreat.path(entry)[::-1], LONGEST_LEG)), self.muster)


def callable_to(area: Area, units: list[UnitInfoModel]) -> list[UnitInfoModel]:
    return [unit for unit in units if area.distance_to(cell_of(unit)) <= area.radius + TURN_OUT_RANGE]


def disc(center: tuple[int, int], radius: float) -> list[tuple[int, int]]:
    span = math.ceil(radius)
    return [(center[0] + dx, center[1] + dy) for dy in range(-span, span + 1) for dx in range(-span, span + 1) if math.hypot(dx, dy) <= radius]
