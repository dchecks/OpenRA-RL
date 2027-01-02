import base64
from array import array

import pytest

from openra_env.bots import LOBBY_BOTS
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import DEFENSE_LANE, POWER, POWER_PLANT, RIFLEMAN, Structure
from openra_env.bots.goal_bot.map_view import MapView
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.planner import Planner
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, EconomyInfo, MapInfoModel, OpenRAObservation, ProductionInfoModel, UnitInfoModel

ALLIED_BASE = ["powr", "proc", "tent", "weap"]
SOVIET_BASE = ["powr", "proc", "barr", "weap"]
FULL_BASE = ("fact", "powr", "proc", "tent", "weap")
MCV = UnitInfoModel(actor_id=1, type="mcv", cell_x=40, cell_y=40)
CHANNELS = 9


def observed(tick: int = 100, buildings: tuple[str, ...] = ("fact",), units: tuple[UnitInfoModel, ...] = (), production: tuple[ProductionInfoModel, ...] = (),
             available: list[str] | None = None, cash: int = 0) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, buildings=[BuildingInfoModel(actor_id=index + 1, type=kind) for index, kind in enumerate(buildings)], units=list(units),
                             production=list(production), available_production=ALLIED_BASE if available is None else available, economy=grid(buildings, cash))


def grid(buildings: tuple[str, ...], cash: int) -> EconomyInfo:
    power = [POWER.get(kind, 0) for kind in buildings]
    return EconomyInfo(cash=cash, power_provided=sum(amount for amount in power if amount > 0), power_drained=-sum(amount for amount in power if amount < 0))


def harvesters(count: int) -> tuple[UnitInfoModel, ...]:
    return tuple(UnitInfoModel(actor_id=100 + index, type="harv") for index in range(count))


def build(item: str) -> CommandModel:
    return CommandModel(action=ActionType.BUILD, item_type=item)


def train(item: str) -> CommandModel:
    return CommandModel(action=ActionType.TRAIN, item_type=item)


def spatial(width: int, height: int, ore: tuple[tuple[int, int], ...] = (), explored: tuple[tuple[int, int], ...] = (), visible: tuple[tuple[int, int], ...] = ()) -> str:
    values = array("f", [0.0] * (width * height * CHANNELS))
    for x, y in ore:
        values[(y * width + x) * CHANNELS + 2] = 1.0
    for x, y in explored:
        values[(y * width + x) * CHANNELS + 4] = 0.5
    for x, y in visible:
        values[(y * width + x) * CHANNELS + 4] = 1.0
    return base64.b64encode(values.tobytes()).decode("ascii")


def mapped(width: int, height: int, ore: tuple[tuple[int, int], ...] = (), explored: tuple[tuple[int, int], ...] = (), units: tuple[UnitInfoModel, ...] = (MCV,)) -> OpenRAObservation:
    return OpenRAObservation(tick=3, units=list(units), map_info=MapInfoModel(width=width, height=height), spatial_map=spatial(width, height, ore, explored), spatial_channels=CHANNELS)


async def planned() -> GoalBot:
    bot = GoalBot()
    await bot.prepare(mapped(60, 60, ore=((45, 45), (46, 45), (10, 10), (11, 10))))
    return bot


class RiflemanPerRefinery(Goal):

    def achieved(self, obs: OpenRAObservation) -> bool:
        return all(want.met(obs) for want in self.wants(obs))

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [Want(RIFLEMAN, sum(1 for building in obs.buildings if building.type == "proc"))]


class TwoRiflemenPlanner(Planner):

    async def plan(self, obs: OpenRAObservation, intel: Intel) -> list[Goal]:
        return [BuildOrder("guards", [Want(RIFLEMAN, 2)])]


def test_goal_bot_registers_as_a_lobby_bot():
    # Requirement: Goal Bot is discovered from its own folder and listed in the lobby as "Goal Bot".
    assert LOBBY_BOTS["goal-bot"] is GoalBot
    assert GoalBot.lobby_name() == "Goal Bot"


async def test_goals_come_from_the_planner_while_the_game_is_held():
    # Requirement: the bot starts with no goals and orders nothing; its planner sets the goals in prepare(), before play starts,
    # with the scripted planner putting the base, power, load shedding, repairs, storage and economy first, then home defence, air defence, scouting, tech, fortifications, the ore guard,
    # production throughput and the strike.
    bot = GoalBot()

    assert bot.decide(observed()).commands == []
    assert [goal.name for goal in (await planned()).goals] == ["base", "power", "load_shedding", "repairs", "storage", "economy", "guard_base", "air_defence", "scout", "tech", "fortify", "guard_ore", "throughput", "strike"]


async def test_the_bot_plays_whatever_goals_its_planner_gives():
    # Requirement: any Planner can stand in for the scripted one (an LLM later); the bot works towards the goals it returns and nothing else.
    bot = GoalBot()
    bot.planner = TwoRiflemenPlanner()
    await bot.prepare(observed(tick=3, units=(MCV,)))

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


async def test_riflemen_wait_for_a_barracks_then_train_alongside_the_base():
    # Requirement: the home guard's riflemen wait until riflemen are buildable, then train in their own lane while the base goal keeps building.
    assert (await planned()).decide(observed(buildings=("fact", "powr", "proc"))).commands == [build("tent")]
    assert (await planned()).decide(observed(buildings=("fact", "powr", "proc", "tent"), available=ALLIED_BASE + ["e1"], cash=5000)).commands == [build("weap"), train("e1")]


async def test_a_met_goal_orders_nothing_and_a_lost_building_reopens_it():
    # Requirement: goals describe the state to keep; with everything standing nothing is ordered, and a destroyed building is built again.
    bot = GoalBot()
    bot.goals = [BuildOrder("base", [Want(POWER_PLANT)])]
    everything = observed(buildings=FULL_BASE)
    lost_power = everything.model_copy(update={"buildings": [building for building in everything.buildings if building.type != "powr"]})

    assert bot.decide(everything).commands == []
    assert bot.decide(lost_power).commands == [build("powr")]


def test_the_map_view_reads_ore_and_fog_and_groups_ore_into_patches():
    # Requirement: the bot reads ore and fog per cell from the observation's spatial map, and touching ore cells (diagonals included) form one patch.
    obs = mapped(20, 10, ore=((2, 2), (3, 3), (3, 2), (15, 7), (16, 7)), explored=((5, 5),))
    view = MapView(obs)

    assert (view.resources((3, 3)), view.resources((4, 4))) == (1.0, 0.0)
    assert (view.explored((5, 5)), view.visible((5, 5)), view.explored((6, 5))) == (True, False, False)
    assert sorted(sorted(patch.cells) for patch in view.ore_patches()) == [[(2, 2), (3, 2), (3, 3)], [(15, 7), (16, 7)]]


def test_the_survey_finds_home_and_orders_ore_patches_nearest_first():
    # Requirement: before planning, the bot notes its start cell (the MCV) and lists the map's ore patches nearest to it first, for the planner to use.
    intel = Intel()
    intel.survey(mapped(20, 10, ore=((2, 2), (3, 2), (15, 7), (16, 7)), units=(UnitInfoModel(actor_id=1, type="mcv", cell_x=17, cell_y=8),)))

    assert intel.home == (17, 8)
    assert [patch.center for patch in intel.ore_patches] == [(16, 7), (2, 2)]


async def test_a_goal_waits_for_the_goal_it_comes_after():
    # Requirement: a goal with a prerequisite goal (say a second build-out phase after the first) orders nothing until that goal is achieved.
    bot = GoalBot()
    first = BuildOrder("first", [Want(POWER_PLANT)])
    bot.goals = [BuildOrder("second", [Want(RIFLEMAN)], after=first), first]

    assert bot.decide(observed(buildings=("fact",), available=ALLIED_BASE + ["e1"])).commands == [build("powr")]
    assert bot.decide(observed(buildings=("fact", "powr"), available=ALLIED_BASE + ["e1"])).commands == [train("e1")]


async def test_a_goal_that_has_started_keeps_going_when_its_prerequisite_is_lost():
    # Requirement: a prerequisite only gates when a goal starts; once started, losing the prerequisite (say a tech building destroyed) doesn't stop it.
    bot = GoalBot()
    first = BuildOrder("first", [Want(POWER_PLANT)])
    bot.goals = [first, BuildOrder("second", [Want(RIFLEMAN, 2)], after=first)]
    bot.decide(observed(buildings=("fact", "powr"), available=ALLIED_BASE + ["e1"]))

    assert bot.decide(observed(tick=200, buildings=("fact",), available=ALLIED_BASE + ["e1"], cash=1000)).commands == [build("powr"), train("e1")]


async def test_a_building_goes_on_the_cell_its_want_names():
    # Requirement: a want can name a cell; the building it starts is placed there, and a building started without one is placed by the engine.
    bot = GoalBot()
    bot.goals = [BuildOrder("layout", [Want(POWER_PLANT, at=(50, 52))])]
    finished = ProductionInfoModel(queue_type="Building", item="powr", progress=1.0, remaining_ticks=0)
    bot.decide(observed(tick=100))

    assert bot.decide(observed(tick=200, production=(finished,))).commands == [CommandModel(action=ActionType.PLACE_BUILDING, item_type="powr", target_x=50, target_y=52)]


async def test_defences_build_in_their_own_lane_and_go_on_their_cell():
    # Requirement: defences come from the engine's Defense queue, so they build alongside the base's buildings and are placed like them, on their want's cell.
    bot = GoalBot()
    pillbox = Structure("pillbox", ("pbox",), DEFENSE_LANE)
    bot.goals = [BuildOrder("base", [Want(POWER_PLANT, 2)]), BuildOrder("defence", [Want(pillbox, at=(30, 31))])]
    finished = ProductionInfoModel(queue_type="Defense", item="pbox", progress=1.0, remaining_ticks=0)
    power_plant = ProductionInfoModel(queue_type="Building", item="powr", progress=0.5, remaining_ticks=200)

    assert bot.decide(observed(tick=100, buildings=("fact", "powr"), available=ALLIED_BASE + ["pbox"], cash=1000)).commands == [build("powr"), build("pbox")]
    assert bot.decide(observed(tick=200, buildings=("fact", "powr"), production=(power_plant, finished))).commands == [CommandModel(action=ActionType.PLACE_BUILDING, item_type="pbox", target_x=30, target_y=31)]


def power_then_riflemen() -> GoalBot:
    bot = GoalBot()
    bot.goals = [BuildOrder("first", [Want(POWER_PLANT)]), BuildOrder("second", [Want(RIFLEMAN)])]
    return bot


async def test_lower_priority_goals_only_start_what_the_spare_money_covers():
    # Requirement: the highest-priority goal that wants something starts it as long as everything already in production is paid for; goals below it
    # only start an item the money left after everything in production and started this step can pay for in full, so the army never starves the base.
    training = ProductionInfoModel(queue_type="Vehicle", item="harv", progress=0.5, remaining_ticks=300, remaining_cost=550)

    assert power_then_riflemen().decide(observed(available=ALLIED_BASE + ["e1"], cash=0)).commands == [build("powr")]
    assert power_then_riflemen().decide(observed(available=ALLIED_BASE + ["e1"], cash=350)).commands == [build("powr")]
    assert power_then_riflemen().decide(observed(available=ALLIED_BASE + ["e1"], cash=950, production=(training,))).commands == [build("powr"), train("e1")]
    assert power_then_riflemen().decide(observed(available=ALLIED_BASE + ["e1"], cash=500, production=(training,))).commands == []


async def test_the_ore_guard_watches_the_nearest_patch_outside_the_base():
    # Requirement: the home guard already covers ore inside the base, so the ore guard takes the nearest patch outside the home area, and there is none when all ore is at home.
    bot = await planned()
    guard = next(goal for goal in bot.goals if goal.name == "guard_ore")

    assert guard.area.center in [(10, 10), (11, 10)]
    home_only = GoalBot()
    await home_only.prepare(mapped(60, 60, ore=((45, 45), (46, 45))))
    assert "guard_ore" not in [goal.name for goal in home_only.goals]
