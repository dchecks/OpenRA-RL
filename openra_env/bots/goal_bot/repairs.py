import logging

from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation

logger = logging.getLogger(__name__)

REPAIR_BELOW = 0.75


class Repairs(Goal):
    def __init__(self, name: str, after: Goal | None = None):
        super().__init__(name, after)
        self.pacer = Pacer()

    def damaged(self, obs: OpenRAObservation) -> list[BuildingInfoModel]:
        return [building for building in obs.buildings if building.hp_percent < REPAIR_BELOW and not building.is_repairing]

    def achieved(self, obs: OpenRAObservation) -> bool:
        return not self.damaged(obs)

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return []

    def orders(self, obs: OpenRAObservation) -> list[CommandModel]:
        commands = []
        for building in self.damaged(obs):
            if not self.pacer.ready(building.actor_id, obs.tick):
                continue
            self.pacer.hold(building.actor_id, obs.tick)
            logger.info(f"{building.actor_id}: Repairing {building.type} hp={building.hp_percent:.0%} at={(building.cell_x, building.cell_y)} tick={obs.tick}")
            commands.append(CommandModel(action=ActionType.REPAIR, actor_id=building.actor_id))
        return commands
