import logging

from openra_env.bots.base import ObservationBot
from openra_env.bots.goal_bot.evasion import Evasion
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.headroom import committed_surplus
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BUILDING_LANE, DEFENSE_LANE
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.bots.goal_bot.planner import Planner, ScriptedPlanner
from openra_env.models import ActionType, CommandModel, OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)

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
        self.started: set[str] = set()
        self.lanes = Pacer()
        self.jobs: dict[str, Want] = {}
        self.evasion = Evasion()

    async def prepare(self, obs: OpenRAObservation):
        self.intel.survey(obs)
        logger.info(f"Planning planner={type(self.planner).__name__} tick={obs.tick}")
        self.goals = await self.planner.plan(obs, self.intel)
        logger.info(f"Planned goals={[goal.name for goal in self.goals]} tick={obs.tick}")

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        self.intel.update(obs)
        for goal in self.goals:
            goal.observe(obs)
        self.track_achieved(obs)
        active = [goal for goal in self.goals if goal.name not in self.achieved and self.has_started(obs, goal)]
        self.muster(obs, active)
        for goal in active:
            goal.turn_out(obs, active)
        commands = self.place_finished(obs) + self.produce(obs, active)
        for goal in active:
            commands += goal.orders(obs)
        dodges = self.evasion.orders(obs, self.intel.view)
        return OpenRAAction(commands=[command for command in commands if not self.evasion.evading(command.actor_id)] + dodges)

    def has_started(self, obs: OpenRAObservation, goal: Goal) -> bool:
        if goal.name not in self.started and goal.ready(obs):
            self.started.add(goal.name)
            logger.info(f"{goal.name}: Goal started tick={obs.tick}")
        return goal.name in self.started

    def track_achieved(self, obs: OpenRAObservation):
        achieved = {goal.name for goal in self.goals if goal.achieved(obs)}
        for name in sorted(achieved - self.achieved):
            logger.info(f"{name}: Goal achieved tick={obs.tick}")
        for name in sorted(self.achieved - achieved):
            logger.info(f"{name}: Goal no longer achieved tick={obs.tick}")
        self.achieved = achieved

    def muster(self, obs: OpenRAObservation, active: list[Goal]):
        claimed: set[int] = set()
        for goal in self.goals:
            for squad in goal.squads():
                squad.prune(obs)
                if goal not in active and squad.actor_ids:
                    logger.info(f"{goal.name}: Squad released units={sorted(squad.actor_ids)} tick={obs.tick}")
                    squad.disband()
                claimed |= squad.actor_ids
        for goal in active:
            for squad in goal.squads():
                recruits = squad.fill(obs, claimed)
                claimed |= {unit.actor_id for unit in recruits}
                for unit in recruits:
                    logger.info(f"{goal.name}: Enlisted {unit.type} id={unit.actor_id} squad={len(squad.actor_ids)}/{squad.size()} tick={obs.tick}")

    def produce(self, obs: OpenRAObservation, active: list[Goal]) -> list[CommandModel]:
        commands = []
        funds = obs.economy.cash + obs.economy.ore - sum(entry.remaining_cost for entry in obs.production)
        surplus = committed_surplus(obs)
        on_hold = 0
        leading = True
        for goal in active:
            wants = goal.next_wants(obs)
            for want in wants:
                lane = want.item.lane
                cost = want.item.cost(obs)
                power = want.item.power(obs)
                if not self.lane_free(obs, lane) or funds < (0 if leading else cost):
                    continue
                if power < 0 and surplus + power < 0:
                    on_hold = max(on_hold, -power)
                    logger.debug(f"{goal.name}: Holding {want.item.name} reason=power power={power} surplus={surplus} tick={obs.tick}")
                    continue
                logger.info(f"{goal.name}: Starting {want.item.name} lane={lane} owned={want.item.owned(obs)} target={want.count} at={want.at} cost={cost} funds={funds} power={power} surplus={surplus} tick={obs.tick}")
                commands.append(want.item.order(obs))
                self.jobs[lane] = want
                self.lanes.hold(lane, obs.tick)
                funds -= cost
                surplus += min(power, 0)
            if wants:
                leading = False
        if on_hold != self.intel.power_on_hold:
            logger.info(f"Power for buildings held back changed from={self.intel.power_on_hold} to={on_hold} tick={obs.tick}")
        self.intel.power_on_hold = on_hold
        return commands

    def place_finished(self, obs: OpenRAObservation) -> list[CommandModel]:
        commands = []
        for entry in obs.production:
            lane = entry.queue_type
            if lane not in PLACEMENT_LANES or entry.remaining_ticks != 0 or not self.lanes.ready(lane, obs.tick):
                continue
            cell = self.placement_cell(lane, entry.item)
            logger.info(f"Placing {entry.item} lane={lane} at={cell} tick={obs.tick}")
            commands.append(CommandModel(action=ActionType.PLACE_BUILDING, item_type=entry.item, target_x=cell[0], target_y=cell[1]))
            self.lanes.hold(lane, obs.tick)
        return commands

    def placement_cell(self, lane: str, item: str) -> tuple[int, int]:
        job = self.jobs.get(lane)
        if job is None or job.at is None or item not in job.item.types:
            return AUTO_PLACE
        return job.at

    def lane_free(self, obs: OpenRAObservation, lane: str) -> bool:
        return self.lanes.ready(lane, obs.tick) and not any(entry.queue_type == lane for entry in obs.production)
