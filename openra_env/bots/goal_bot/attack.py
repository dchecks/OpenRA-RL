import logging

from openra_env.bots.goal_bot.goal import Goal
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import Structure
from openra_env.bots.goal_bot.map_view import distance
from openra_env.bots.goal_bot.military import MilitaryGoal
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import DEFENCE_RANGES, SWEEP_REACH, Battlefield, Group, Objective, Wave
from openra_env.models import BuildingInfoModel, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

RENDEZVOUS_REACH = 2.0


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
        self.raised = 1
        self.forming = Wave(f"{name} wave 1", squad, intel, self.pacer, None)
        self.waves: list[Wave] = []

    def squads(self) -> list[Squad]:
        return [self.squad] + [wave.squad for wave in self.waves]

    def achieved(self, obs: OpenRAObservation) -> bool:
        return bool(self.intel.enemy_bases) and not self.standing() and set(self.starts()) <= self.cleared

    def observe(self, obs: OpenRAObservation):
        super().observe(obs)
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
            logger.info(f"{wave.name}: Wave ended tick={obs.tick}")
            self.waves.remove(wave)
        recruits = self.squad.members(obs)
        if self.rally is None and not self.set_rally(obs, recruits):
            return []
        self.watch_defences(obs)
        if recruits and len(recruits) >= self.squad.size():
            self.field(obs)
        commands = self.forming.regroup(obs, self.squad.members(obs))
        fallen = next((wave for wave in self.waves if wave.fallen), None)
        for wave in list(self.waves):
            joining = fallen is not None and not wave.fallen and wave.muster == self.rally
            objective = Objective(fallen.muster, RENDEZVOUS_REACH) if joining else self.objective(wave.squad.members(obs))
            if objective is None:
                continue
            commands += wave.orders(obs, objective)
            if joining and wave.arrived(objective):
                fallen.absorb(obs, wave)
                self.waves.remove(wave)
            else:
                self.settle(obs, wave, objective)
        return commands

    def standing(self) -> list[BuildingInfoModel]:
        return [building for building in self.intel.enemy_buildings.values() if building.actor_id not in self.unreachable]

    def starts(self) -> list[tuple[int, int]]:
        return [min(self.intel.enemy_spawns, key=lambda spawn: distance(spawn, base), default=base) for base in self.intel.enemy_bases.values()]

    def lead(self, obs: OpenRAObservation) -> tuple[int, int]:
        for wave in self.waves:
            members = wave.squad.members(obs)
            if members:
                return Group(members).anchor()
        return self.intel.home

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

    def set_rally(self, obs: OpenRAObservation, recruits: list[UnitInfoModel]) -> bool:
        objective = self.objective(recruits)
        if objective is None or not recruits:
            return False
        start = Group(recruits).anchor()
        self.rally = Battlefield(self.intel, obs).rally(start, objective.cell)
        self.forming.muster = self.rally
        logger.info(f"{self.name}: Rally point at={self.rally} from={start} toward={objective.cell} tick={obs.tick}")
        return True

    def watch_defences(self, obs: OpenRAObservation):
        defences = frozenset(actor_id for actor_id, building in self.intel.enemy_buildings.items() if building.type in DEFENCE_RANGES)
        if defences == self.defences:
            return
        logger.info(f"{self.name}: Defences changed known={len(defences)} spotted={sorted(defences - self.defences)} cleared={sorted(self.defences - defences)} tick={obs.tick}")
        self.defences = defences
        for wave in [self.forming] + self.waves:
            wave.reroute()

    def field(self, obs: OpenRAObservation):
        fielded = Squad({})
        fielded.actor_ids = set(self.squad.actor_ids)
        self.squad.disband()
        self.forming.squad = fielded
        self.waves.append(self.forming)
        logger.info(f"{self.forming.name}: Wave formed units={sorted(fielded.actor_ids)} at={self.rally} waves={len(self.waves)} tick={obs.tick}")
        self.raised += 1
        self.forming = Wave(f"{self.name} wave {self.raised}", self.squad, self.intel, self.pacer, self.rally)

    def settle(self, obs: OpenRAObservation, wave: Wave, objective: Objective):
        if objective.actor_id != 0 and objective.actor_id == self.target_id and wave.stuck(objective):
            logger.info(f"{self.name}: Target unreachable id={self.target_id} at={objective.cell} tick={obs.tick}")
            self.unreachable.add(self.target_id)
            self.target_id = 0
            self.lock_on(obs)
        elif objective.actor_id == 0 and objective.cell == self.sweep and (wave.stuck(objective) or wave.arrived(objective)):
            logger.info(f"{self.name}: Start position swept at={self.sweep} tick={obs.tick}")
            self.cleared.add(self.sweep)
