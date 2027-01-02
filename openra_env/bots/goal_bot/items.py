from abc import ABC, abstractmethod

from openra_env.models import ActionType, CommandModel, OpenRAObservation, UnitInfoModel

BUILDING_LANE = "Building"
DEFENSE_LANE = "Defense"
INFANTRY_LANE = "Infantry"
VEHICLE_LANE = "Vehicle"
DEPLOY_LANE = "Deploy"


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


class ProducedItem(Item):
    action = ActionType.BUILD

    def available(self, obs: OpenRAObservation) -> bool:
        return any(kind in obs.available_production for kind in self.types)

    def order(self, obs: OpenRAObservation) -> CommandModel:
        kind = next(kind for kind in self.types if kind in obs.available_production)
        return CommandModel(action=self.action, item_type=kind)


class Structure(ProducedItem):
    def __init__(self, name: str, types: tuple[str, ...], lane: str = BUILDING_LANE):
        super().__init__(name, types, lane)

    def owned(self, obs: OpenRAObservation) -> int:
        return sum(1 for building in obs.buildings if building.type in self.types)


class Unit(ProducedItem):
    action = ActionType.TRAIN

    def owned(self, obs: OpenRAObservation) -> int:
        return sum(1 for unit in obs.units if unit.type in self.types)


class DeployedStructure(Structure):
    def __init__(self, name: str, types: tuple[str, ...], source: str):
        super().__init__(name, types, DEPLOY_LANE)
        self.source = source

    def available(self, obs: OpenRAObservation) -> bool:
        return self.idle_source(obs) is not None

    def order(self, obs: OpenRAObservation) -> CommandModel:
        return CommandModel(action=ActionType.DEPLOY, actor_id=self.idle_source(obs).actor_id)

    def idle_source(self, obs: OpenRAObservation) -> UnitInfoModel | None:
        return next((unit for unit in obs.units if unit.type == self.source and unit.is_idle), None)


CONSTRUCTION_YARD = DeployedStructure("construction_yard", ("fact",), "mcv")
POWER_PLANT = Structure("power_plant", ("powr",))
ORE_REFINERY = Structure("ore_refinery", ("proc",))
BARRACKS = Structure("barracks", ("tent", "barr"))
WAR_FACTORY = Structure("war_factory", ("weap",))
HARVESTER = Unit("harvester", ("harv",), VEHICLE_LANE)
RIFLEMAN = Unit("rifleman", ("e1",), INFANTRY_LANE)
