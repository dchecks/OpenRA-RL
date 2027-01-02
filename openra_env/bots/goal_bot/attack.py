import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import Structure
from openra_env.bots.goal_bot.map_view import Area, distance
from openra_env.bots.goal_bot.military import MilitaryGoal
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import DEFENCE_RANGES, GROUP_RADIUS, SWEEP_REACH, Battlefield, Group, Objective, Wave, callable_to
from openra_env.models import BuildingInfoModel, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

ASSAULT_WAVES = 2
ASSAULT_READINESS = 0.8
RENDEZVOUS_REACH = 2.0
MERGE_RADIUS = 2 * GROUP_RADIUS


class Attack(MilitaryGoal):
    def __init__(self, name: str, squad: Squad, targets: list[Structure], intel: Intel, after: Goal | None = None):
        super().__init__(name, squad, after)
        self.targets = targets
        self.intel = intel
        self.target_id = 0
        self.unreachable: set[int] = set()
        self.cleared: set[tuple[int, int]] = set()
        self.sweep: tuple[int, int] | None = None
        self.defences: frozenset[int] = frozenset()
        self.rally: tuple[int, int] | None = None
        self.post: tuple[int, int] | None = None
        self.posted: Objective | None = None
        self.lent: set[int] = set()
        self.raised = 1
        self.forming = Wave(f"{name} wave 1", squad, intel, self.pacer, None)
        self.waves: list[Wave] = []

    def squads(self) -> list[Squad]:
        return [self.squad] + [wave.squad for wave in self.waves]

    def achieved(self, obs: OpenRAObservation) -> bool:
        return bool(self.intel.enemy_bases) and not self.standing() and set(self.starts()) <= self.cleared

    def observe(self, obs: OpenRAObservation):
        super().observe(obs)
        self.lent = set()
        for wave in self.waves:
            wave.squad.observe(obs, self.name)
        if self.target_id != 0 and self.target_id not in self.intel.enemy_buildings:
            logger.info(f"{self.name}: Target gone id={self.target_id} tick={obs.tick}")
            self.target_id = 0
            self.unreachable.clear()
        if self.target_id == 0:
            self.lock_on(obs)
        if self.standing():
            return
        self.cleared.update(start for start in self.starts() if self.intel.view.visible(start))
        unswept = [start for start in self.starts() if start not in self.cleared]
        if self.sweep not in unswept:
            self.sweep = min(unswept, key=lambda start: distance(start, self.lead(obs)), default=None)

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        for wave in [wave for wave in self.waves if not wave.squad.members(obs)]:
            logger.info(f"{wave.name}: Wave ended launched={wave.launched} tick={obs.tick}")
            self.waves.remove(wave)
        recruits = self.squad.members(obs)
        if self.rally is None and not self.set_rally(obs, recruits):
            return []
        self.watch_defences(obs)
        self.place_post(obs)
        if recruits and len(recruits) >= self.squad.size() and not self.squad.actor_ids & self.lent:
            self.field(obs)
        commands = self.forming.hold(obs, self.rally, self.lent)
        for wave in list(self.waves):
            commands += self.command(obs, wave)
        self.merge(obs)
        return commands

    def spare(self, obs: OpenRAObservation, area: Area) -> list[UnitInfoModel]:
        massing = self.squad.members(obs) + [member for wave in self.waves if not wave.launched for member in wave.squad.members(obs)]
        spared = [unit for unit in callable_to(area, massing) if unit.actor_id not in self.lent]
        self.lent |= {unit.actor_id for unit in spared}
        for wave in [self.forming] + self.waves:
            wave.errands.forget(self.lent)
        return spared

    def standing(self) -> list[BuildingInfoModel]:
        return [building for building in self.intel.enemy_buildings.values() if building.actor_id not in self.unreachable]

    def starts(self) -> list[tuple[int, int]]:
        return [min(self.intel.enemy_spawns, key=lambda spawn: distance(spawn, base), default=base) for base in self.intel.enemy_bases.values()]

    def leaders(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        for wave in sorted(self.waves, key=lambda wave: not wave.launched):
            members = wave.squad.members(obs)
            if members:
                return members
        return self.squad.members(obs)

    def lead(self, obs: OpenRAObservation) -> tuple[int, int]:
        leaders = self.leaders(obs)
        return Group(leaders).anchor() if leaders else self.intel.home

    def priority(self, building: BuildingInfoModel) -> int:
        return next((rank for rank, target in enumerate(self.targets) if building.type in target.types), len(self.targets))

    def lock_on(self, obs: OpenRAObservation):
        standing = self.standing()
        if not standing:
            return
        lead = self.lead(obs)
        building = min(standing, key=lambda candidate: (self.priority(candidate), distance((candidate.cell_x, candidate.cell_y), lead)))
        self.target_id = building.actor_id
        logger.info(f"{self.name}: Target locked {building.type} id={building.actor_id} owner={building.owner} at={(building.cell_x, building.cell_y)} priority={self.priority(building)} tick={obs.tick}")

    def objective(self, members: list[UnitInfoModel]) -> Objective | None:
        if self.target_id != 0:
            building = self.intel.enemy_buildings[self.target_id]
            return Objective((building.cell_x, building.cell_y), Group(members).reach(), building.actor_id)
        return None if self.sweep is None else Objective(self.sweep, SWEEP_REACH)

    def assault_strength(self) -> float:
        return ASSAULT_WAVES * self.squad.size() * ASSAULT_READINESS

    def set_rally(self, obs: OpenRAObservation, recruits: list[UnitInfoModel]) -> bool:
        objective = self.objective(recruits)
        if objective is None or not recruits:
            return False
        start = Group(recruits).anchor()
        self.rally = Battlefield(self.intel, obs).rally(start, objective.cell)
        self.forming.station(self.rally)
        logger.info(f"{self.name}: Rally point at={self.rally} from={start} toward={objective.cell} tick={obs.tick}")
        return True

    def watch_defences(self, obs: OpenRAObservation):
        defences = frozenset(actor_id for actor_id, building in self.intel.enemy_buildings.items() if building.type in DEFENCE_RANGES)
        if defences == self.defences:
            return
        logger.info(f"{self.name}: Defences changed known={len(defences)} spotted={sorted(defences - self.defences)} cleared={sorted(self.defences - defences)} tick={obs.tick}")
        self.defences = defences
        self.posted = None
        for wave in [self.forming] + self.waves:
            wave.reroute()

    def place_post(self, obs: OpenRAObservation):
        objective = self.objective(self.leaders(obs))
        if objective is None or objective.same(self.posted):
            return
        self.posted = objective
        self.post = Battlefield(self.intel, obs).post(self.rally, objective)
        logger.info(f"{self.name}: Forward post at={self.post} objective={objective.cell} id={objective.actor_id} from={self.rally} tick={obs.tick}")

    def field(self, obs: OpenRAObservation):
        fielded = Squad({})
        fielded.actor_ids = set(self.squad.actor_ids)
        self.squad.disband()
        self.forming.squad = fielded
        self.waves.append(self.forming)
        logger.info(f"{self.forming.name}: Wave formed units={sorted(fielded.actor_ids)} at={self.rally} waves={len(self.waves)} tick={obs.tick}")
        self.raised += 1
        self.forming = Wave(f"{self.name} wave {self.raised}", self.squad, self.intel, self.pacer, self.rally)

    def command(self, obs: OpenRAObservation, wave: Wave) -> list[CommandModel]:
        objective = self.objective(wave.squad.members(obs))
        if not wave.launched:
            if objective is None or not self.ready_to_march(obs, wave):
                return wave.hold(obs, self.rally, self.lent)
            logger.info(f"{wave.name}: Marching out strength={wave.group(obs).strength():.1f} needed={self.assault_strength():.1f} via post={self.post or self.rally} tick={obs.tick}")
        elif objective is None or wave.beaten(obs):
            logger.info(f"{wave.name}: Falling back to rally={self.rally} strength={wave.group(obs).strength():.1f} launched_with={wave.strength:.1f} tick={obs.tick}")
            return wave.hold(obs, self.rally, self.lent)
        if not wave.staged:
            stop = Objective(self.post or self.rally, RENDEZVOUS_REACH)
            commands = wave.go(obs, stop)
            if wave.arrived(stop):
                wave.staged = True
                logger.info(f"{wave.name}: Staged at post={stop.cell} assaulting id={objective.actor_id} at={objective.cell} tick={obs.tick}")
            return commands
        commands = wave.go(obs, objective)
        self.settle(obs, wave, objective)
        return commands

    def ready_to_march(self, obs: OpenRAObservation, wave: Wave) -> bool:
        if wave.squad.actor_ids & self.lent or not wave.gathered(obs) or wave.group(obs).strength() < self.assault_strength():
            return False
        return all(other.launched for other in self.waves if other is not wave)

    def merge(self, obs: OpenRAObservation):
        for absorber in sorted(self.waves, key=lambda wave: not wave.launched):
            if absorber not in self.waves:
                continue
            anchor = absorber.group(obs).anchor()
            for other in [wave for wave in self.waves if wave is not absorber and wave.launched == absorber.launched and distance(wave.group(obs).anchor(), anchor) <= MERGE_RADIUS]:
                absorber.absorb(obs, other)
                self.waves.remove(other)

    def settle(self, obs: OpenRAObservation, wave: Wave, objective: Objective):
        if objective.actor_id != 0 and objective.actor_id == self.target_id and wave.stuck(objective):
            logger.info(f"{self.name}: Target unreachable id={self.target_id} at={objective.cell} tick={obs.tick}")
            self.unreachable.add(self.target_id)
            self.target_id = 0
            self.lock_on(obs)
        elif objective.actor_id == 0 and objective.cell == self.sweep and (wave.stuck(objective) or wave.arrived(objective)):
            logger.info(f"{self.name}: Start position swept at={self.sweep} tick={obs.tick}")
            self.cleared.add(self.sweep)
