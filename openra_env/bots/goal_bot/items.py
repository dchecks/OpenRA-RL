from abc import ABC, abstractmethod

from openra_env.models import ActionType, CommandModel, OpenRAObservation, UnitInfoModel

BUILDING_LANE = "Building"
DEFENSE_LANE = "Defense"
INFANTRY_LANE = "Infantry"
VEHICLE_LANE = "Vehicle"
DEPLOY_LANE = "Deploy"
EMPTY_CELL = "_"
PASSABLE_CELL = "="


class Item(ABC):
    def __init__(self, name: str, types: tuple[str, ...], lane: str):
        self.name = name
        self.types = types
        self.lane = lane

    def queued(self, obs: OpenRAObservation) -> int:
        return sum(1 for entry in obs.production if entry.item in self.types)

    @abstractmethod
    def owned(self, obs: OpenRAObservation) -> int:
        ...

    @abstractmethod
    def available(self, obs: OpenRAObservation) -> bool:
        ...

    @abstractmethod
    def order(self, obs: OpenRAObservation) -> CommandModel:
        ...


class Footprint:
    def __init__(self, rows: str):
        lines = rows.split()
        marks = [((x, y), mark) for y, line in enumerate(lines) for x, mark in enumerate(line)]
        self.width = len(lines[0])
        self.height = len(lines)
        self.cells = [cell for cell, mark in marks if mark != EMPTY_CELL]
        self.open = [cell for cell, mark in marks if mark == PASSABLE_CELL]
        self.solid = [cell for cell, mark in marks if mark not in (EMPTY_CELL, PASSABLE_CELL)]


class ProducedItem(Item):
    action = ActionType.BUILD

    def available(self, obs: OpenRAObservation) -> bool:
        return any(kind in obs.available_production for kind in self.types)

    def order(self, obs: OpenRAObservation) -> CommandModel:
        kind = next(kind for kind in self.types if kind in obs.available_production)
        return CommandModel(action=self.action, item_type=kind)


class Structure(ProducedItem):
    def __init__(self, name: str, types: tuple[str, ...], lane: str = BUILDING_LANE, footprint: str = "x"):
        super().__init__(name, types, lane)
        self.footprint = Footprint(footprint)

    def owned(self, obs: OpenRAObservation) -> int:
        return sum(1 for building in obs.buildings if building.type in self.types)


class Refinery(Structure):
    def __init__(self, name: str, types: tuple[str, ...], footprint: str, dock: tuple[int, int]):
        super().__init__(name, types, BUILDING_LANE, footprint)
        self.dock = dock


class Unit(ProducedItem):
    action = ActionType.TRAIN

    def owned(self, obs: OpenRAObservation) -> int:
        return sum(1 for unit in obs.units if unit.type in self.types)


class DeployedStructure(Structure):
    def __init__(self, name: str, types: tuple[str, ...], source: str, footprint: str, offset: tuple[int, int], build_radius: int):
        super().__init__(name, types, DEPLOY_LANE, footprint)
        self.source = source
        self.offset = offset
        self.build_radius = build_radius

    def available(self, obs: OpenRAObservation) -> bool:
        return self.idle_source(obs) is not None

    def order(self, obs: OpenRAObservation) -> CommandModel:
        return CommandModel(action=ActionType.DEPLOY, actor_id=self.idle_source(obs).actor_id)

    def idle_source(self, obs: OpenRAObservation) -> UnitInfoModel | None:
        return next((unit for unit in obs.units if unit.type == self.source and unit.is_idle), None)


CONSTRUCTION_YARD = DeployedStructure("construction_yard", ("fact",), "mcv", "xxX xxx XxX ===", (-1, -1), 16)
POWER_PLANT = Structure("power_plant", ("powr",), footprint="xx xx ==")
ORE_REFINERY = Refinery("ore_refinery", ("proc",), "_X_ xxx X== ===", (1, 2))
BARRACKS = Structure("barracks", ("tent", "barr"), footprint="xx xx ==")
WAR_FACTORY = Structure("war_factory", ("weap",), footprint="xxx xxx ===")
RADAR_DOME = Structure("radar_dome", ("dome",), footprint="xx xx ==")
TECH_CENTER = Structure("tech_center", ("atek", "stek"), footprint="XxX XxX ===")
SERVICE_DEPOT = Structure("service_depot", ("fix",), footprint="_+_ +++ _+_")
PILLBOX = Structure("pillbox", ("pbox",), DEFENSE_LANE)
CAMO_PILLBOX = Structure("camo_pillbox", ("hbox",), DEFENSE_LANE)
TURRET = Structure("turret", ("gun",), DEFENSE_LANE)
FLAME_TOWER = Structure("flame_tower", ("ftur",), DEFENSE_LANE)
TESLA_COIL = Structure("tesla_coil", ("tsla",), DEFENSE_LANE)
AA_GUN = Structure("aa_gun", ("agun",), DEFENSE_LANE)
SAM_SITE = Structure("sam_site", ("sam",), DEFENSE_LANE, "xx")
SILO = Structure("silo", ("silo",), DEFENSE_LANE)
HARVESTER = Unit("harvester", ("harv",), VEHICLE_LANE)
RIFLEMAN = Unit("rifleman", ("e1",), INFANTRY_LANE)
BATTLE_TANK = Unit("battle_tank", ("4tnk", "3tnk", "2tnk"), VEHICLE_LANE)
LIGHT_TANK = Unit("light_tank", ("1tnk",), VEHICLE_LANE)
ROCKET_SOLDIER = Unit("rocket_soldier", ("e3",), INFANTRY_LANE)
ASSAULT_INFANTRY = Unit("assault_infantry", ("shok", "e4", "e2"), INFANTRY_LANE)
ARTILLERY = Unit("artillery", ("arty", "v2rl"), VEHICLE_LANE)
FLAK_TRUCK = Unit("flak_truck", ("ftrk",), VEHICLE_LANE)
