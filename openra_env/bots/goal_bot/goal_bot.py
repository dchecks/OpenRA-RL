import logging

from openra_env.bots.base import ObservationBot
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BUILDING_LANE, DEFENSE_LANE
from openra_env.bots.goal_bot.planner import Planner, ScriptedPlanner
from openra_env.models import ActionType, CommandModel, OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)

ORDER_LATENCY_TICKS = 25
AUTO_PLACE = (0, 0)
PLACEMENT_LANES = (BUILDING_LANE, DEFENSE_LANE)


class GoalBot(ObservationBot):
    lobby_type = "goal-bot"

    @classmethod
    def lobby_name(cls) -> str:
        return "Goal Bot"

    def __init__(self):
        self.planner: Planner = ScriptedPlanner()
        self.intel = Intel()
        self.goals: list[Goal] = []
        self.achieved: set[str] = set()
        self.holds: dict[str, int] = {}
        self.jobs: dict[str, Want] = {}

    async def prepare(self, obs: OpenRAObservation):
        self.intel.survey(obs)
        logger.info(f"Planning planner={type(self.planner).__name__} tick={obs.tick}")
        self.goals = await self.planner.plan(obs, self.intel)
        logger.info(f"Planned goals={[goal.name for goal in self.goals]} tick={obs.tick}")

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        self.track_achieved(obs)
        commands = self.place_finished(obs)
        for goal in self.goals:
            if not goal.ready(obs):
                continue
            for want in goal.next_wants(obs):
                lane = want.item.lane
                if not self.lane_free(obs, lane):
                    continue
                logger.info(f"{goal.name}: Starting {want.item.name} lane={lane} owned={want.item.owned(obs)} target={want.count} at={want.at} tick={obs.tick} cash={obs.economy.cash}")
                commands.append(want.item.order(obs))
                self.jobs[lane] = want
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
        commands = []
        for entry in obs.production:
            lane = entry.queue_type
            if lane not in PLACEMENT_LANES or entry.remaining_ticks != 0 or obs.tick < self.holds.get(lane, 0):
                continue
            cell = self.placement_cell(lane, entry.item)
            logger.info(f"Placing {entry.item} lane={lane} at={cell} tick={obs.tick}")
            commands.append(CommandModel(action=ActionType.PLACE_BUILDING, item_type=entry.item, target_x=cell[0], target_y=cell[1]))
            self.hold(obs, lane)
        return commands

    def placement_cell(self, lane: str, item: str) -> tuple[int, int]:
        job = self.jobs.get(lane)
        if job is None or job.at is None or item not in job.item.types:
            return AUTO_PLACE
        return job.at

    def lane_free(self, obs: OpenRAObservation, lane: str) -> bool:
        return obs.tick >= self.holds.get(lane, 0) and not any(entry.queue_type == lane for entry in obs.production)

    def hold(self, obs: OpenRAObservation, lane: str):
        self.holds[lane] = obs.tick + ORDER_LATENCY_TICKS
