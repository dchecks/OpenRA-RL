from openra_env.bots.goal_bot.items import Unit
from openra_env.models import OpenRAObservation, UnitInfoModel


class Squad:
    def __init__(self, item: Unit, size: int):
        self.item = item
        self.size = size
        self.actor_ids: set[int] = set()

    def members(self, obs: OpenRAObservation) -> list[UnitInfoModel]:
        return [unit for unit in obs.units if unit.actor_id in self.actor_ids]

    def prune(self, obs: OpenRAObservation):
        self.actor_ids &= {unit.actor_id for unit in obs.units}

    def fill(self, obs: OpenRAObservation, claimed: set[int]) -> list[UnitInfoModel]:
        room = self.size - len(self.actor_ids)
        recruits = [unit for unit in obs.units if unit.type in self.item.types and unit.actor_id not in claimed][:max(room, 0)]
        self.actor_ids.update(unit.actor_id for unit in recruits)
        return recruits

    def disband(self):
        self.actor_ids.clear()
