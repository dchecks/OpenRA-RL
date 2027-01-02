import logging
from collections import deque

from openra_env.bots.goal_bot.map_view import MapView, OrePatch, distance
from openra_env.bots.goal_bot.pacer import TICKS_PER_MINUTE
from openra_env.models import BuildingInfoModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

START_TYPES = ("mcv", "fact")
INCOME_WINDOW_TICKS = 3 * TICKS_PER_MINUTE
SIGHTING_WINDOW_TICKS = 3 * TICKS_PER_MINUTE
HIT_MEMORY_TICKS = 150
ENEMY = "enemy"


class Intel:
    def __init__(self):
        self.home = (0, 0)
        self.ore_patches: list[OrePatch] = []
        self.enemy_spawns: list[tuple[int, int]] = []
        self.enemy_players: set[str] = set()
        self.enemy_buildings: dict[int, BuildingInfoModel] = {}
        self.enemy_bases: dict[str, tuple[int, int]] = {}
        self.enemy_units: dict[int, UnitInfoModel] = {}
        self.enemy_units_seen_at: dict[int, int] = {}
        self.view: MapView | None = None
        self.earnings: deque[tuple[int, int]] = deque()
        self.building_health: dict[int, float] = {}
        self.power_on_hold = 0
        self.hit_at: dict[int, int] = {}

    def survey(self, obs: OpenRAObservation):
        starts = [(unit.cell_x, unit.cell_y) for unit in obs.units if unit.type in START_TYPES] + [(building.cell_x, building.cell_y) for building in obs.buildings if building.type in START_TYPES]
        self.home = starts[0]
        self.ore_patches = sorted(MapView(obs).ore_patches(), key=lambda patch: patch.distance_to(self.home))
        spawns = [(spawn.cell_x, spawn.cell_y) for spawn in obs.map_info.spawn_points]
        own_spawn = min(spawns, key=lambda spawn: distance(spawn, self.home), default=None)
        self.enemy_spawns = [spawn for spawn in spawns if spawn != own_spawn]
        nearest = self.ore_patches[0].center if self.ore_patches else None
        logger.info(f"Surveyed home={self.home} ore_patches={len(self.ore_patches)} nearest_patch={nearest} own_spawn={own_spawn} enemy_spawns={len(self.enemy_spawns)}")
        self.update(obs)

    def update(self, obs: OpenRAObservation):
        self.view = MapView(obs)
        self.enemy_players = {player.internal_name for player in obs.players if player.relationship == ENEMY}
        seen = {building.actor_id: building for building in obs.visible_enemy_buildings if building.owner in self.enemy_players}
        for building in seen.values():
            if building.owner not in self.enemy_bases:
                self.enemy_bases[building.owner] = (building.cell_x, building.cell_y)
                logger.info(f"{building.owner}: Base located at={self.enemy_bases[building.owner]} by={building.type} tick={obs.tick}")
        gone = [actor_id for actor_id, building in self.enemy_buildings.items() if actor_id not in seen and self.view.visible((building.cell_x, building.cell_y))]
        for actor_id in gone:
            building = self.enemy_buildings.pop(actor_id)
            logger.info(f"{actor_id}: Enemy {building.type} gone owner={building.owner} at={(building.cell_x, building.cell_y)} tick={obs.tick}")
        self.enemy_buildings.update(seen)
        self.sight_enemy_units(obs)
        self.track_hits(obs)
        self.earnings.append((obs.tick, obs.economy.earned))
        while len(self.earnings) > 1 and self.earnings[1][0] <= obs.tick - INCOME_WINDOW_TICKS:
            self.earnings.popleft()

    def sight_enemy_units(self, obs: OpenRAObservation):
        for unit in obs.visible_enemies:
            if unit.owner not in self.enemy_players:
                continue
            if unit.actor_id not in self.enemy_units:
                logger.debug(f"{unit.actor_id}: Enemy {unit.type} sighted owner={unit.owner} at={(unit.cell_x, unit.cell_y)} tick={obs.tick}")
            self.enemy_units[unit.actor_id] = unit
            self.enemy_units_seen_at[unit.actor_id] = obs.tick
        stale = [actor_id for actor_id, tick in self.enemy_units_seen_at.items() if tick <= obs.tick - SIGHTING_WINDOW_TICKS]
        for actor_id in stale:
            unit = self.enemy_units.pop(actor_id)
            last_seen = self.enemy_units_seen_at.pop(actor_id)
            logger.debug(f"{actor_id}: Enemy {unit.type} forgotten owner={unit.owner} last_seen={last_seen} tick={obs.tick}")

    def track_hits(self, obs: OpenRAObservation):
        was_attacked = bool(self.hit_at)
        standing = {building.actor_id: building for building in obs.buildings}
        for building in standing.values():
            if building.hp_percent < self.building_health.get(building.actor_id, building.hp_percent):
                self.hit_at[building.actor_id] = obs.tick
        self.hit_at = {actor_id: tick for actor_id, tick in self.hit_at.items() if actor_id in standing and tick > obs.tick - HIT_MEMORY_TICKS}
        self.building_health = {actor_id: building.hp_percent for actor_id, building in standing.items()}
        if bool(self.hit_at) != was_attacked:
            hit = [f"{standing[actor_id].type}@{(standing[actor_id].cell_x, standing[actor_id].cell_y)}" for actor_id in sorted(self.hit_at)]
            logger.info(f"{'Base under attack buildings=' + str(hit) if self.hit_at else 'Base no longer under attack'} tick={obs.tick}")

    def attacked_buildings(self, obs: OpenRAObservation) -> list[BuildingInfoModel]:
        return [building for building in obs.buildings if building.actor_id in self.hit_at]

    def income_per_minute(self) -> int | None:
        (first_tick, first_earned), (last_tick, last_earned) = self.earnings[0], self.earnings[-1]
        if last_tick - first_tick < INCOME_WINDOW_TICKS:
            return None
        return round((last_earned - first_earned) * TICKS_PER_MINUTE / (last_tick - first_tick))

    def enemies_located(self) -> bool:
        return self.enemy_players <= self.enemy_bases.keys()
