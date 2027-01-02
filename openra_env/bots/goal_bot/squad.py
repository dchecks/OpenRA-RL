from openra_env.bots.goal_bot.items import Unit
from openra_env.models import OpenRAObservation, UnitInfoModel


class Squad:
    def __init__(self, composition: dict[Unit, int]):
        self.composition = composition
        self.actor_ids: set[int] = set()

    def observe(self, obs: OpenRAObservation, goal: str):
        pass

    def size(self) -> int:
        return sum(self.composition.values())

    def members(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        return [unit for unit in obs.units if unit.actor_id in self.actor_ids]

    def count(self, obs: OpenRAObservation, item: Unit) -> int:
        return sum(1 for unit in self.members(obs) if unit.type in item.types)

    def prune(self, obs: OpenRAObservation):
        self.actor_ids &= {unit.actor_id for unit in obs.units}

    def fill(self, obs: OpenRAObservation, claimed: set[int]) -> list[UnitInfoModel]:
        recruits = []
        for item, wanted in self.composition.items():
            room = wanted - self.count(obs, item)
            free = [unit for unit in obs.units if unit.type in item.types and unit.actor_id not in claimed and unit.actor_id not in self.actor_ids]
            recruits += free[:max(room, 0)]
        self.actor_ids.update(unit.actor_id for unit in recruits)
        return recruits

    def disband(self):
        self.actor_ids.clear()
