from openra_env.bots.goal_bot.capacity import Capacity
from openra_env.bots.goal_bot.economy import Economy
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.headroom import Power, Storage
from openra_env.bots.goal_bot.intel import INCOME_WINDOW_TICKS, Intel
from openra_env.bots.goal_bot.build_order import BuildOrder
from openra_env.bots.goal_bot.goal import Want
from openra_env.bots.goal_bot.items import BARRACKS, BASE_DEFENCE, BEST_POWER_PLANT, ORE_REFINERY, POWER_PLANT, RIFLEMAN, WAR_FACTORY, Structure
from openra_env.bots.goal_bot.load_shedding import LoadShedding
from openra_env.bots.goal_bot.throughput import SPARE_CASH, SURPLUS_TICKS, Throughput
from openra_env.bots.goal_bot.pacer import TICKS_PER_MINUTE
from openra_env.bots.goal_bot.sites import Sites
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, EconomyInfo, OpenRAObservation, ProductionInfoModel
from tests.test_goal_bot import ALLIED_BASE, build, harvesters, observed


class PlotsDesign:

    def __init__(self, plots: int):
        self.plots = plots

    def site(self, item: Structure) -> tuple[int, int] | None:
        if self.plots == 0:
            return None
        self.plots -= 1
        return (50 + self.plots, 50)


def sites(item: Structure, plots: int = 10) -> Sites:
    return Sites(PlotsDesign(plots), item)


def per_window(income_per_minute: int) -> int:
    return income_per_minute * INCOME_WINDOW_TICKS // TICKS_PER_MINUTE


def powered(provided: int, drained: int, production: tuple[ProductionInfoModel, ...] = ()) -> OpenRAObservation:
    return observed(buildings=("fact", "powr", "proc"), production=production).model_copy(update={"economy": EconomyInfo(power_provided=provided, power_drained=drained)})


def earning(tick: int, earned: int, buildings: tuple[str, ...] = ("fact", "powr", "proc"), harvester_count: int = 2) -> OpenRAObservation:
    obs = observed(tick=tick, buildings=buildings, units=harvesters(harvester_count), available=ALLIED_BASE + ["harv"])
    return obs.model_copy(update={"economy": obs.economy.model_copy(update={"earned": earned})})


def test_power_adds_a_plant_whenever_the_surplus_drops_below_its_margin():
    # Requirement: the power goal keeps power provided minus drained at or above its margin, building one power plant at a time until it is.
    bot = GoalBot()
    bot.goals = [Power("power", 30, sites(POWER_PLANT), bot.intel)]
    queued = ProductionInfoModel(queue_type="Building", item="powr", progress=0.2, remaining_ticks=300)

    assert bot.decide(powered(100, 80)).commands == [build("powr")]
    assert bot.decide(powered(100, 60).model_copy(update={"tick": 200})).commands == []
    assert bot.decide(powered(100, 90, production=(queued,)).model_copy(update={"tick": 300})).commands == []


def stocked(ore: int, capacity: int) -> OpenRAObservation:
    obs = observed(buildings=("fact", "powr", "proc"), available=ALLIED_BASE + ["silo"])
    return obs.model_copy(update={"economy": obs.economy.model_copy(update={"ore": ore, "resource_capacity": capacity})})


def test_storage_adds_a_silo_when_stored_ore_nears_capacity():
    # Requirement: harvesters can't unload into full storage, so the storage goal builds a silo, one at a time, whenever stored ore passes STORAGE_FULL of capacity.
    bot = GoalBot()
    bot.goals = [Storage("storage", sites(Structure("silo", ("silo",))))]

    assert bot.decide(stocked(1700, 2000)).commands == [build("silo")]
    assert bot.decide(stocked(1000, 2000).model_copy(update={"tick": 200})).commands == []


def test_power_uses_basic_plants_only_against_low_power_and_advanced_ones_for_headroom():
    # Requirement: basic power plants are only built to get out of low power; the margin above that is kept with advanced power plants once they can be built.
    def best_power() -> GoalBot:
        bot = GoalBot()
        bot.goals = [Power("power", 30, sites(BEST_POWER_PLANT), bot.intel)]
        return bot

    assert best_power().decide(powered(100, 80)).commands == []
    assert best_power().decide(powered(100, 120)).commands == [build("powr")]
    assert best_power().decide(powered(100, 80).model_copy(update={"available_production": ALLIED_BASE + ["apwr"]})).commands == [build("apwr")]


def test_income_is_measured_per_minute_over_the_last_few_minutes_of_earnings():
    # Requirement: income per minute comes from the credits earned over the last INCOME_WINDOW_TICKS, which smooths out single harvester unloads,
    # and is unknown until a full window has been seen.
    intel = Intel()
    intel.update(earning(0, 0))
    intel.update(earning(INCOME_WINDOW_TICKS // 2, 400))
    assert intel.income_per_minute() is None
    intel.update(earning(INCOME_WINDOW_TICKS, 1000))
    intel.update(earning(INCOME_WINDOW_TICKS * 2, 4000))

    assert intel.income_per_minute() == round(3000 * TICKS_PER_MINUTE / INCOME_WINDOW_TICKS)


def test_economy_keeps_two_harvesters_per_refinery_and_adds_a_refinery_while_income_falls_short():
    # Requirement: the economy goal keeps two harvesters per refinery; with those running and a full window's income below its target, it builds another refinery.
    bot = GoalBot()
    bot.goals = [Economy("economy", 1500, bot.intel, sites(ORE_REFINERY))]

    assert bot.decide(earning(0, 0, harvester_count=1)).commands == [CommandModel(action=ActionType.TRAIN, item_type="harv")]
    assert bot.decide(earning(INCOME_WINDOW_TICKS, per_window(600))).commands == [build("proc")]


def test_economy_waits_a_window_after_a_new_refinery_before_judging_income_again():
    # Requirement: after a refinery is added the economy goal measures a fresh window of income before it considers another, so it doesn't overbuild on old numbers.
    bot = GoalBot()
    bot.goals = [Economy("economy", 5000, bot.intel, sites(ORE_REFINERY))]
    two_refineries = ("fact", "powr", "proc", "proc")
    bot.decide(earning(0, 0))

    assert bot.decide(earning(INCOME_WINDOW_TICKS, per_window(500), buildings=two_refineries, harvester_count=4)).commands == []
    assert bot.decide(earning(INCOME_WINDOW_TICKS * 2, per_window(1500), buildings=two_refineries, harvester_count=4)).commands == [build("proc")]


def test_economy_is_achieved_when_a_full_window_of_income_meets_its_target():
    # Requirement: the economy goal is achieved once the measured income per minute reaches its target.
    bot = GoalBot()
    bot.goals = [Economy("economy", 1000, bot.intel, sites(ORE_REFINERY))]
    bot.decide(earning(0, 0))
    bot.decide(earning(INCOME_WINDOW_TICKS, per_window(1200)))

    assert "economy" in bot.achieved


def test_economy_stays_achieved_through_small_dips_in_income():
    # Requirement: once met, the economy goal stays achieved until income falls below HOLD_FRACTION of its target, so lumpy earnings don't flip it back and forth.
    bot = GoalBot()
    bot.goals = [Economy("economy", 1000, bot.intel, sites(ORE_REFINERY))]
    bot.decide(earning(0, 0))
    bot.decide(earning(INCOME_WINDOW_TICKS, per_window(1000)))
    bot.decide(earning(INCOME_WINDOW_TICKS * 2, per_window(1000) + per_window(900)))

    assert "economy" in bot.achieved
    bot.decide(earning(INCOME_WINDOW_TICKS * 3, per_window(1000) + per_window(900) + per_window(700)))
    assert "economy" not in bot.achieved


def test_economy_adds_refineries_only_where_the_base_design_has_a_site():
    # Requirement: the economy goal only adds a refinery where the base design has room for one by the ore, so it stops instead of building refineries away from ore.
    bot = GoalBot()
    bot.goals = [Economy("economy", 5000, bot.intel, sites(ORE_REFINERY, plots=1))]
    bot.decide(earning(0, 0))

    assert bot.decide(earning(INCOME_WINDOW_TICKS * 2, per_window(500))).commands == []


def test_capacity_sizes_its_producers_from_the_measured_build_time():
    # Requirement: capacity for N units a minute needs enough producers to build them, worked out from the unit's build time as measured in production;
    # until it has been measured one producer is wanted.
    bot = GoalBot()
    capacity = Capacity("infantry_capacity", sites(BARRACKS), RIFLEMAN, 30)
    bot.goals = [capacity]
    training = ProductionInfoModel(queue_type="Infantry", item="e1", progress=0.5, remaining_ticks=60)

    assert bot.decide(observed(buildings=("fact", "powr"))).commands == [build("tent")]
    assert bot.decide(observed(tick=200, buildings=("fact", "powr", "tent"), production=(training,))).commands == [build("tent")]
    assert (capacity.build_ticks, capacity.producers_needed()) == (120, 3)


def test_new_buildings_go_on_the_cells_the_design_reserved_for_them():
    # Requirement: a goal that adds buildings asks the base design for the cell of each new one, once, and the building is placed there.
    bot = GoalBot()
    plants = sites(POWER_PLANT)
    bot.goals = [Power("power", 30, plants, bot.intel)]
    bot.decide(powered(100, 80))
    finished = ProductionInfoModel(queue_type="Building", item="powr", progress=1.0, remaining_ticks=0)

    assert bot.decide(powered(100, 80, production=(finished,)).model_copy(update={"tick": 200})).commands == [CommandModel(action=ActionType.PLACE_BUILDING, item_type="powr", target_x=59, target_y=50)]
    assert plants.reserved == {2: (59, 50)}


def test_a_power_hungry_building_waits_while_a_power_plant_goes_up_first():
    # Requirement: a building whose drain would put the base into low power isn't started, not even alongside the plant that will power it; the power goal
    # sees what's held back and builds a plant first, and the building goes ahead once that plant is standing.
    bot = GoalBot()
    bot.goals = [Power("power", 30, sites(BEST_POWER_PLANT), bot.intel), BuildOrder("fortify", [Want(BASE_DEFENCE)])]
    base = ("fact", "powr", "proc", "weap")

    assert bot.decide(observed(buildings=base, available=ALLIED_BASE + ["tsla"], cash=5000)).commands == []
    assert bot.intel.power_on_hold == 80
    assert bot.decide(observed(tick=200, buildings=base, available=ALLIED_BASE + ["tsla"], cash=5000)).commands == [build("powr")]
    assert bot.decide(observed(tick=300, buildings=base + ("powr",), available=ALLIED_BASE + ["tsla"], cash=5000)).commands == [build("tsla")]


def shed_scene(tick: int, provided: int, drained: int, powered: bool = True, attacked: bool = False) -> OpenRAObservation:
    dome = BuildingInfoModel(actor_id=60, type="dome", is_powered=powered, hp_percent=0.5 if attacked else 1.0)
    coil = BuildingInfoModel(actor_id=61, type="tsla")
    return OpenRAObservation(tick=tick, buildings=[dome, coil], economy=EconomyInfo(power_provided=provided, power_drained=drained))


def test_low_power_switches_off_the_radar_first_and_back_on_when_power_returns():
    # Requirement: in low power the least important consumers are switched off one at a time, the radar dome first, and switched back on once the
    # surplus covers them again.
    bot = GoalBot()
    bot.goals = [LoadShedding("load_shedding", bot.intel)]

    assert bot.decide(shed_scene(100, 100, 120)).commands == [CommandModel(action=ActionType.POWER_DOWN, actor_id=60)]
    assert bot.decide(shed_scene(200, 100, 80, powered=False)).commands == []
    assert bot.decide(shed_scene(300, 200, 80, powered=False)).commands == [CommandModel(action=ActionType.POWER_DOWN, actor_id=60)]


def test_money_piling_up_adds_production_buildings_one_at_a_time():
    # Requirement: when spare money stays above SPARE_CASH for SURPLUS_TICKS, production can't keep up with income, so another war factory is added,
    # then a barracks, one at a time and only once the previous one stands.
    bot = GoalBot()
    throughput = Throughput("throughput", sites(WAR_FACTORY), sites(BARRACKS))
    bot.goals = [throughput]
    base = ("fact", "powr", "powr", "proc", "tent", "weap")

    assert bot.decide(observed(tick=100, buildings=base, cash=SPARE_CASH)).commands == []
    assert bot.decide(observed(tick=100 + SURPLUS_TICKS, buildings=base, cash=SPARE_CASH)).commands == [build("weap")]
    assert bot.decide(observed(tick=200 + 2 * SURPLUS_TICKS, buildings=base, cash=SPARE_CASH)).commands == [build("weap")]
    assert throughput.targets == {"war_factory": 2, "barracks": 1}
    with_second = base + ("weap",)
    bot.decide(observed(tick=300 + 2 * SURPLUS_TICKS, buildings=with_second, cash=SPARE_CASH))
    assert bot.decide(observed(tick=300 + 3 * SURPLUS_TICKS, buildings=with_second, cash=SPARE_CASH)).commands == [build("tent")]
