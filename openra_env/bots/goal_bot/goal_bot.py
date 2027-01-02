import logging

from openra_env.bots.base import ObservationBot
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.items import BARRACKS, BUILDING_LANE, CONSTRUCTION_YARD, HARVESTER, ORE_REFINERY, POWER_PLANT, RIFLEMAN, WAR_FACTORY
from openra_env.models import ActionType, CommandModel, OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)

ORDER_LATENCY_TICKS = 25


class GoalBot(ObservationBot):
    lobby_type = "goal-bot"

    @classmethod
    def lobby_name(cls) -> str:
        return "Goal Bot"

    def __init__(self):
        base = Goal("base", [Want(CONSTRUCTION_YARD), Want(POWER_PLANT), Want(ORE_REFINERY), Want(BARRACKS), Want(WAR_FACTORY)])
        economy = Goal("economy", [Want(ORE_REFINERY), Want(HARVESTER, 4), Want(ORE_REFINERY, 2, after=base)])
        infantry = Goal("infantry", [Want(RIFLEMAN, 6)])
        self.goals = [base, economy, infantry]
        self.achieved: set[str] = set()
        self.holds: dict[str, int] = {}

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        self.track_achieved(obs)
        commands = self.place_finished(obs)
        for goal in self.goals:
            for want in goal.next_wants(obs):
                lane = want.item.lane
                if not self.lane_free(obs, lane):
                    continue
                logger.info(f"{goal.name}: Starting {want.item.name} lane={lane} owned={want.item.owned(obs)} target={want.count} tick={obs.tick} cash={obs.economy.cash}")
                commands.append(want.item.order(obs))
                self.hold(obs, lane)
        return OpenRAAction(commands=commands)

    def track_achieved(self, obs: OpenRAObservation):
        achieved = {goal.name for goal in self.goals if goal.achieved(obs)}
        for name in sorted(achieved - self.achieved):
            logger.info(f"{name}: Goal achieved tick={obs.tick}")
        for name in sorted(self.achieved - achieved):
            logger.info(f"{name}: Goal no longer achieved tick={obs.tick}")
        self.achieved = achieved

    def place_finished(self, obs: OpenRAObservation) -> list[CommandModel]:
        if obs.tick < self.holds.get(BUILDING_LANE, 0):
            return []
        finished = [entry.item for entry in obs.production if entry.queue_type == BUILDING_LANE and entry.remaining_ticks == 0]
        for item in finished:
            logger.info(f"Placing {item} tick={obs.tick}")
        if finished:
            self.hold(obs, BUILDING_LANE)
        return [CommandModel(action=ActionType.PLACE_BUILDING, item_type=item) for item in finished]

    def lane_free(self, obs: OpenRAObservation, lane: str) -> bool:
        return obs.tick >= self.holds.get(lane, 0) and not any(entry.queue_type == lane for entry in obs.production)

    def hold(self, obs: OpenRAObservation, lane: str):
        self.holds[lane] = obs.tick + ORDER_LATENCY_TICKS
