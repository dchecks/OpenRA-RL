import pytest

from openra_env.bots import LOBBY_BOTS
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.goal_bot import ORDER_LATENCY_TICKS, GoalBot
from openra_env.bots.goal_bot.items import RIFLEMAN
from openra_env.bots.goal_bot.planner import Planner
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation, ProductionInfoModel, UnitInfoModel

ALLIED_BASE = ["powr", "proc", "tent", "weap"]
SOVIET_BASE = ["powr", "proc", "barr", "weap"]
FULL_BASE = ("fact", "powr", "proc", "tent", "weap")


def observed(tick: int = 100, buildings: tuple[str, ...] = ("fact",), units: tuple[UnitInfoModel, ...] = (), production: tuple[ProductionInfoModel, ...] = (),
             available: list[str] | None = None) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, buildings=[BuildingInfoModel(actor_id=index + 1, type=kind) for index, kind in enumerate(buildings)], units=list(units),
                             production=list(production), available_production=ALLIED_BASE if available is None else available)


def harvesters(count: int) -> tuple[UnitInfoModel, ...]:
    return tuple(UnitInfoModel(actor_id=100 + index, type="harv") for index in range(count))


def build(item: str) -> CommandModel:
    return CommandModel(action=ActionType.BUILD, item_type=item)


def train(item: str) -> CommandModel:
    return CommandModel(action=ActionType.TRAIN, item_type=item)


async def planned() -> GoalBot:
    bot = GoalBot()
    await bot.prepare(observed(tick=3, buildings=(), available=[]))
    return bot


class RiflemanPerRefinery(Goal):

    def achieved(self, obs: OpenRAObservation) -> bool:
        return all(want.met(obs) for want in self.wants(obs))

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [Want(RIFLEMAN, sum(1 for building in obs.buildings if building.type == "proc"))]


class TwoRiflemenPlanner(Planner):

    async def plan(self, obs: OpenRAObservation) -> list[Goal]:
        return [BuildOrder("guards", [Want(RIFLEMAN, 2)])]


def test_goal_bot_registers_as_a_lobby_bot():
    # Requirement: Goal Bot is discovered from its own folder and listed in the lobby as "Goal Bot".
    assert LOBBY_BOTS["goal-bot"] is GoalBot
    assert GoalBot.lobby_name() == "Goal Bot"


async def test_goals_come_from_the_planner_while_the_game_is_held():
    # Requirement: the bot starts with no goals and orders nothing; its planner sets the goals in prepare(), before play starts,
    # with the scripted planner giving base, economy and infantry in that priority.
    bot = GoalBot()

    assert bot.decide(observed()).commands == []
    assert [goal.name for goal in (await planned()).goals] == ["base", "economy", "infantry"]


async def test_the_bot_plays_whatever_goals_its_planner_gives():
    # Requirement: any Planner can stand in for the scripted one (an LLM later); the bot works towards the goals it returns and nothing else.
    bot = GoalBot()
    bot.planner = TwoRiflemenPlanner()
    await bot.prepare(observed(tick=3))

    assert bot.decide(observed(buildings=FULL_BASE, available=ALLIED_BASE + ["e1"])).commands == [train("e1")]


async def test_a_goal_type_works_out_its_wants_from_the_game():
    # Requirement: a goal type decides for itself what it wants from the current state; the bot schedules whatever it asks for.
    bot = GoalBot()
    bot.goals = [RiflemanPerRefinery("guards")]
    riflemen = tuple(UnitInfoModel(actor_id=300 + index, type="e1") for index in range(2))

    assert bot.decide(observed(buildings=FULL_BASE + ("proc",), units=riflemen, available=ALLIED_BASE + ["e1"])).commands == []
    assert bot.decide(observed(buildings=FULL_BASE + ("proc", "proc"), units=riflemen, available=ALLIED_BASE + ["e1"])).commands == [train("e1")]


async def test_deploys_the_idle_mcv_when_there_is_no_construction_yard():
    # Requirement: the base goal gets its Construction Yard by deploying the MCV; an MCV that is already busy deploying is left alone.
    mcv = UnitInfoModel(actor_id=7, type="mcv", is_idle=True)

    assert (await planned()).decide(observed(buildings=(), units=(mcv,), available=[])).commands == [CommandModel(action=ActionType.DEPLOY, actor_id=7)]
    assert (await planned()).decide(observed(buildings=(), units=(mcv.model_copy(update={"is_idle": False}),), available=[])).commands == []


@pytest.mark.parametrize("owned, available, expected", [
    (("fact",), ALLIED_BASE, "powr"),
    (("fact", "powr"), ALLIED_BASE, "proc"),
    (("fact", "powr", "proc"), ALLIED_BASE, "tent"),
    (("fact", "powr", "proc"), SOVIET_BASE, "barr"),
    (("fact", "powr", "proc", "barr"), SOVIET_BASE, "weap"),
])
async def test_base_goes_up_power_plant_refinery_barracks_then_war_factory(owned, available, expected):
    # Requirement: the base goal builds Power Plant, Ore Refinery, Barracks (whichever the faction builds), then War Factory, one at a time.
    assert (await planned()).decide(observed(buildings=owned, available=available)).commands == [build(expected)]


async def test_places_a_finished_building_and_starts_nothing_while_one_is_in_progress():
    # Requirement: a finished building is placed (the engine picks the cell), and no new building starts while the building queue is busy.
    finished = ProductionInfoModel(queue_type="Building", item="powr", progress=1.0, remaining_ticks=0)
    in_progress = ProductionInfoModel(queue_type="Building", item="powr", progress=0.5, remaining_ticks=200)

    assert (await planned()).decide(observed(production=(finished,))).commands == [CommandModel(action=ActionType.PLACE_BUILDING, item_type="powr")]
    assert (await planned()).decide(observed(production=(in_progress,))).commands == []


async def test_a_lane_waits_for_its_order_to_take_effect_before_the_next():
    # Requirement: the engine applies orders a few ticks late, so after an order a lane waits ORDER_LATENCY_TICKS instead of queueing the same thing twice.
    bot = await planned()
    bot.decide(observed(tick=100))

    assert bot.decide(observed(tick=100 + ORDER_LATENCY_TICKS - 1)).commands == []
    assert bot.decide(observed(tick=100 + ORDER_LATENCY_TICKS)).commands == [build("powr")]


async def test_infantry_waits_for_a_barracks_then_trains_alongside_the_base():
    # Requirement: the infantry goal does nothing until riflemen are buildable, then trains in its own lane while the base goal keeps building.
    assert (await planned()).decide(observed(buildings=("fact", "powr", "proc"))).commands == [build("tent")]
    assert (await planned()).decide(observed(buildings=("fact", "powr", "proc", "tent"), available=ALLIED_BASE + ["e1"])).commands == [build("weap"), train("e1")]


async def test_economy_adds_harvesters_once_buildable_and_expands_once_the_base_stands():
    # Requirement: the economy goal trains harvesters once the war factory makes them buildable; only after the base goal is achieved does it build
    # a second power plant and then a second refinery, so the extra refinery's drain (110 against one plant's 100) never leaves the base on low power.
    almost_base = observed(buildings=("fact", "powr", "proc", "tent"), units=harvesters(1), available=ALLIED_BASE + ["harv"])
    full_base = observed(buildings=FULL_BASE, units=harvesters(1), available=ALLIED_BASE + ["harv"])
    second_plant = observed(buildings=FULL_BASE + ("powr",), units=harvesters(4), available=ALLIED_BASE + ["harv"])

    assert (await planned()).decide(almost_base).commands == [build("weap"), train("harv")]
    assert (await planned()).decide(full_base).commands == [train("harv"), build("powr")]
    assert (await planned()).decide(second_plant).commands == [build("proc")]


async def test_a_met_goal_orders_nothing_and_a_lost_building_reopens_it():
    # Requirement: goals describe the state to keep; with everything standing nothing is ordered, and a destroyed building is built again.
    everything = observed(buildings=FULL_BASE + ("powr", "proc"), units=harvesters(4) + tuple(UnitInfoModel(actor_id=200 + index, type="e1") for index in range(6)))
    lost_power = everything.model_copy(update={"buildings": [building for building in everything.buildings if building.type != "powr"]})

    assert (await planned()).decide(everything).commands == []
    assert (await planned()).decide(lost_power).commands == [build("powr")]
