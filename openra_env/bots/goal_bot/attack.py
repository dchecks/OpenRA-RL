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
        self.front: Wave | None = None
        self.peak = 0.0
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
            logger.info(f"{wave.name}: Wave ended front={wave is self.front} tick={obs.tick}")
            self.waves.remove(wave)
            if wave is self.front:
                self.front = None
        recruits = self.squad.members(obs)
        if self.rally is None and not self.set_rally(obs, recruits):
            return []
        self.watch_defences(obs)
        self.place_post(obs)
        if recruits and len(recruits) >= self.squad.size() and not self.lent:
            self.field(obs)
        self.forming.station(self.rally)
        commands = self.forming.regroup(obs, [recruit for recruit in self.squad.members(obs) if recruit.actor_id not in self.lent])
        for wave in list(self.waves):
            commands += self.lead_front(obs, wave) if wave is self.front else self.bring_up(obs, wave)
        self.merge(obs)
        return commands

    def spare(self, obs: OpenRAObservation, area: Area) -> list[UnitInfoModel]:
        spared = [recruit for recruit in callable_to(area, self.squad.members(obs)) if recruit.actor_id not in self.lent]
        self.lent |= {recruit.actor_id for recruit in spared}
        self.forming.errands.forget(self.lent)
        return spared

    def standing(self) -> list[BuildingInfoModel]:
        return [building for building in self.intel.enemy_buildings.values() if building.actor_id not in self.unreachable]

    def starts(self) -> list[tuple[int, int]]:
        return [min(self.intel.enemy_spawns, key=lambda spawn: distance(spawn, base), default=base) for base in self.intel.enemy_bases.values()]

    def leaders(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        for wave in ([self.front] if self.front else []) + self.waves:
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
        return ASSAULT_WAVES * self.squad.size()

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

    def lead_front(self, obs: OpenRAObservation, front: Wave) -> list[CommandModel]:
        post = self.post or self.rally
        objective = self.objective(front.squad.members(obs))
        strength = front.group(obs).strength()
        if front.launched:
            if objective is not None and not front.beaten(obs):
                commands = front.go(obs, objective)
                self.settle(obs, front, objective)
                return commands
            logger.info(f"{front.name}: Front falling back to post at={post} strength={strength:.1f} launched_with={front.strength:.1f} tick={obs.tick}")
            self.peak = strength
            return front.hold(obs, post)
        self.peak = max(self.peak, strength)
        if strength < self.peak / 2 and post != self.rally:
            logger.info(f"{front.name}: Forward post lost at={post} strength={strength:.1f} peak={self.peak:.1f} falling back to rally={self.rally} tick={obs.tick}")
            self.post = self.rally
            self.peak = strength
            return front.hold(obs, self.rally)
        if objective is not None and front.muster == post and front.gathered(obs) and strength >= self.assault_strength():
            logger.info(f"{front.name}: Assault strength massed strength={strength:.1f} needed={self.assault_strength():.1f} at={post} tick={obs.tick}")
            self.peak = 0.0
            commands = front.go(obs, objective)
            self.settle(obs, front, objective)
            return commands
        return front.hold(obs, post)

    def bring_up(self, obs: OpenRAObservation, wave: Wave) -> list[CommandModel]:
        post = self.post or self.rally
        anchor = wave.group(obs).anchor()
        fallback = min((post, self.rally), key=lambda point: distance(point, anchor))
        if wave.beaten(obs):
            logger.info(f"{wave.name}: Falling back to={fallback} strength={wave.group(obs).strength():.1f} launched_with={wave.strength:.1f} tick={obs.tick}")
            wave.fallen = True
        posted = wave.muster == post
        if self.front is None and (posted or (wave.fallen and fallback == post)):
            return self.promote(obs, wave)
        if wave.fallen:
            return wave.hold(obs, fallback)
        if (not wave.launched and not wave.gathered(obs)) or (posted and not self.front.launched):
            return wave.hold(obs, wave.muster)
        objective = self.objective(wave.squad.members(obs)) if posted else Objective(post, RENDEZVOUS_REACH)
        if objective is None:
            return wave.hold(obs, wave.muster)
        commands = wave.go(obs, objective)
        if not posted and wave.arrived(objective):
            logger.info(f"{wave.name}: Reached post at={post} front={self.front.name if self.front else None} tick={obs.tick}")
            wave.station(post)
        return commands

    def promote(self, obs: OpenRAObservation, wave: Wave) -> list[CommandModel]:
        self.front = wave
        wave.fallen = False
        self.peak = wave.group(obs).strength()
        logger.info(f"{wave.name}: Front holding at post={self.post or self.rally} strength={self.peak:.1f} needed={self.assault_strength():.1f} tick={obs.tick}")
        return wave.hold(obs, self.post or self.rally)

    def merge(self, obs: OpenRAObservation):
        for absorber in sorted(self.waves, key=lambda wave: (wave is not self.front, not wave.launched)):
            if absorber not in self.waves:
                continue
            anchor = absorber.group(obs).anchor()
            for other in [wave for wave in self.waves if wave not in (absorber, self.front) and distance(wave.group(obs).anchor(), anchor) <= MERGE_RADIUS]:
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
