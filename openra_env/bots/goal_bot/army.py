import logging
from collections import Counter

from openra_env.bots.goal_bot.intel import ENEMY, Intel
from openra_env.bots.goal_bot.items import ARTILLERY, ASSAULT_INFANTRY, BARRACKS, BATTLE_TANK, FLAK_TRUCK, FLAME_TOWER, LIGHT_TANK, RADAR_DOME, RIFLEMAN, ROCKET_SOLDIER, SERVICE_DEPOT, TECH_CENTER, TESLA_COIL, WAR_FACTORY, Structure, Unit
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

SELF = "self"
BATTLE_LINE = "battle_line"
ANTI_INFANTRY = "anti_infantry"
ANTI_ARMOUR = "anti_armour"
ANTI_AIR = "anti_air"
SIEGE = "siege"
COUNTER_WEIGHT = 8
SEED_SHARE = 0.1
THREAT_PER_SIGHTING = {ANTI_INFANTRY: 1, ANTI_ARMOUR: 3, BATTLE_LINE: 3, ANTI_AIR: 5, SIEGE: 3}
COUNTERED_BY = {
    "e1": ANTI_INFANTRY, "e2": ANTI_INFANTRY, "e3": ANTI_INFANTRY, "e4": ANTI_INFANTRY, "e7": ANTI_INFANTRY, "shok": ANTI_INFANTRY, "dog": ANTI_INFANTRY,
    "1tnk": ANTI_ARMOUR, "2tnk": ANTI_ARMOUR, "3tnk": ANTI_ARMOUR, "4tnk": ANTI_ARMOUR, "apc": ANTI_ARMOUR, "qtnk": ANTI_ARMOUR,
    "jeep": BATTLE_LINE, "arty": BATTLE_LINE, "v2rl": BATTLE_LINE, "ftrk": BATTLE_LINE, "ttnk": BATTLE_LINE, "ctnk": BATTLE_LINE, "stnk": BATTLE_LINE, "dtrk": BATTLE_LINE,
    "heli": ANTI_AIR, "mh60": ANTI_AIR, "yak": ANTI_AIR, "mig": ANTI_AIR,
    "pbox": SIEGE, "hbox": SIEGE, "gun": SIEGE, "ftur": SIEGE, "tsla": SIEGE,
}
PREREQUISITES: dict[str, tuple[Structure, ...]] = {
    "e1": (BARRACKS,), "e2": (BARRACKS,), "e3": (BARRACKS,), "e4": (BARRACKS, FLAME_TOWER), "shok": (BARRACKS, TECH_CENTER, TESLA_COIL),
    "1tnk": (WAR_FACTORY,), "2tnk": (WAR_FACTORY, SERVICE_DEPOT), "3tnk": (WAR_FACTORY, SERVICE_DEPOT), "4tnk": (WAR_FACTORY, SERVICE_DEPOT, TECH_CENTER),
    "arty": (WAR_FACTORY, RADAR_DOME), "v2rl": (WAR_FACTORY, RADAR_DOME), "ftrk": (WAR_FACTORY,),
}


class Side:
    def __init__(self, name: str, roster: dict[str, tuple[Unit, ...]], doctrine: dict[str, float], threat: dict[str, float]):
        self.name = name
        self.roster = roster
        self.doctrine = doctrine
        self.threat = threat


ALLIED = Side("allied",
              roster={BATTLE_LINE: (BATTLE_TANK, LIGHT_TANK), ANTI_INFANTRY: (RIFLEMAN,), ANTI_ARMOUR: (ROCKET_SOLDIER,), ANTI_AIR: (ROCKET_SOLDIER,), SIEGE: (ARTILLERY,)},
              doctrine={BATTLE_LINE: 3, ANTI_INFANTRY: 2, ANTI_ARMOUR: 2, SIEGE: 1},
              threat={ANTI_INFANTRY: 10, ANTI_ARMOUR: 4, BATTLE_LINE: 6})
SOVIET = Side("soviet",
              roster={BATTLE_LINE: (BATTLE_TANK,), ANTI_INFANTRY: (ASSAULT_INFANTRY,), ANTI_ARMOUR: (ROCKET_SOLDIER,), ANTI_AIR: (FLAK_TRUCK, ROCKET_SOLDIER), SIEGE: (ARTILLERY,)},
              doctrine={BATTLE_LINE: 4, ANTI_INFANTRY: 2, ANTI_ARMOUR: 1, SIEGE: 1},
              threat={ANTI_INFANTRY: 6, ANTI_ARMOUR: 12, BATTLE_LINE: 3})
UNKNOWN = Side("",
               roster={BATTLE_LINE: (BATTLE_TANK,), ANTI_INFANTRY: (RIFLEMAN,), ANTI_ARMOUR: (ROCKET_SOLDIER,), ANTI_AIR: (ROCKET_SOLDIER,), SIEGE: (ARTILLERY,)},
               doctrine={BATTLE_LINE: 3, ANTI_INFANTRY: 2, ANTI_ARMOUR: 2, SIEGE: 1},
               threat={ANTI_INFANTRY: 8, ANTI_ARMOUR: 8, BATTLE_LINE: 4})
SIDES = {side.name: side for side in (ALLIED, SOVIET, UNKNOWN)}


class Balance:
    def __init__(self, intel: Intel, planned: tuple[Structure, ...]):
        self.intel = intel
        self.planned = planned
        self.held: dict[str, int] = {}

    def our_side(self, obs: OpenRAObservation) -> Side:
        return SIDES[next((player.side for player in obs.players if player.relationship == SELF), UNKNOWN.name)]

    def enemy_sides(self, obs: OpenRAObservation) -> list[Side]:
        return [SIDES[player.side] for player in obs.players if player.relationship == ENEMY] or [UNKNOWN]

    def seen(self) -> Counter[str]:
        kinds = [unit.type for unit in self.intel.enemy_units.values()] + [building.type for building in self.intel.enemy_buildings.values()]
        return Counter(kind for kind in kinds if kind in COUNTERED_BY)

    def reachable(self, obs: OpenRAObservation, unit: Unit) -> bool:
        return unit.available(obs) or any(all(structure.owned(obs) or structure in self.planned for structure in PREREQUISITES[kind]) for kind in unit.types)

    def units(self, obs: OpenRAObservation) -> dict[str, Unit]:
        picks = {role: next((unit for unit in candidates if self.reachable(obs, unit)), None) for role, candidates in self.our_side(obs).roster.items()}
        return {role: unit for role, unit in picks.items() if unit is not None}

    def weights(self, obs: OpenRAObservation) -> dict[str, float]:
        threat: Counter[str] = Counter()
        for side in self.enemy_sides(obs):
            threat.update(side.threat)
        for kind, count in self.seen().items():
            role = COUNTERED_BY[kind]
            threat[role] += THREAT_PER_SIGHTING[role] * count
        total = sum(threat.values())
        doctrine = self.our_side(obs).doctrine
        return {role: doctrine.get(role, 0) + COUNTER_WEIGHT * threat[role] / total for role in self.units(obs)}

    def seats(self, weights: dict[str, float], strength: int) -> dict[str, int]:
        if not self.fits(self.held, weights, strength):
            self.held = self.apportion(weights, strength)
        return self.held

    def fits(self, seats: dict[str, int], weights: dict[str, float], strength: int) -> bool:
        total = sum(weights.values())
        if not seats or total <= 0 or not seats.keys() <= weights.keys() or sum(seats.values()) != strength:
            return False
        return all(abs(seats.get(role, 0) - strength * weight / total) < 1 for role, weight in weights.items())

    def apportion(self, weights: dict[str, float], strength: int) -> dict[str, int]:
        ranked = sorted((role for role, weight in weights.items() if weight > 0), key=lambda role: weights[role], reverse=True)
        total = sum(weights.values())
        seats = {role: 0 for role in ranked}
        for role in [role for role in ranked if weights[role] >= SEED_SHARE * total][:strength]:
            seats[role] = 1
        while ranked and sum(seats.values()) < strength:
            role = max(ranked, key=lambda candidate: weights[candidate] / (2 * seats[candidate] + 1))
            seats[role] += 1
        return {role: count for role, count in seats.items() if count}

    def mix(self, obs: OpenRAObservation, strength: int) -> dict[Unit, int]:
        units = self.units(obs)
        composition: dict[Unit, int] = {}
        for role, count in self.seats(self.weights(obs), strength).items():
            composition[units[role]] = composition.get(units[role], 0) + count
        return composition


class ArmySquad(Squad):
    def __init__(self, intel: Intel, strength: int, planned: tuple[Structure, ...] = ()):
        super().__init__({})
        self.strength = strength
        self.balance = Balance(intel, planned)

    def observe(self, obs: OpenRAObservation, goal: str):
        mix = self.balance.mix(obs, self.strength) or self.composition
        if mix != self.composition:
            weights = {role: round(weight, 1) for role, weight in self.balance.weights(obs).items()}
            logger.info(f"{goal}: Army mix changed our={self.balance.our_side(obs).name!r} enemy={[side.name for side in self.balance.enemy_sides(obs)]} seen={dict(self.balance.seen())} "
                        f"weights={weights} mix={ {unit.name: count for unit, count in mix.items()} } strength={self.strength} tick={obs.tick}")
        order = sorted(mix, key=lambda unit: (not unit.available(obs), self.count(obs, unit) / mix[unit]))
        self.composition = {unit: mix[unit] for unit in order}
