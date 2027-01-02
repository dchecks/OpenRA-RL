from openra_env.bots.goal_bot.army import ArmySquad
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.intel import SIGHTING_WINDOW_TICKS
from openra_env.bots.goal_bot.items import SERVICE_DEPOT, WAR_FACTORY, Structure
from openra_env.bots.goal_bot.map_view import OrePatch
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.models import BuildingInfoModel, EconomyInfo, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel
from tests.test_goal_bot import CHANNELS, spatial, train

SIZE = 40
OURS = "Multi0"
THEIRS = "Multi1"
ALLIED = "allied"
SOVIET = "soviet"
ALLIED_ARMY = ("e1", "e3", "1tnk", "2tnk", "arty")
SOVIET_ARMY = ("e1", "e2", "e3", "3tnk", "4tnk", "v2rl", "ftrk")
PATCH = OrePatch([(10, 10)])


def scene(ours: str, theirs: str, tick: int = 100, available: tuple[str, ...] = ALLIED_ARMY, buildings: tuple[str, ...] = (), units: tuple[UnitInfoModel, ...] = (),
          enemies: tuple[UnitInfoModel, ...] = (), enemy_buildings: tuple[BuildingInfoModel, ...] = (), cash: int = 0) -> OpenRAObservation:
    players = [PlayerInfoModel(internal_name=OURS, relationship="self", side=ours), PlayerInfoModel(internal_name=THEIRS, relationship="enemy", side=theirs)]
    return OpenRAObservation(tick=tick, players=players, available_production=list(available), buildings=[BuildingInfoModel(actor_id=500 + index, type=kind) for index, kind in enumerate(buildings)],
                             units=list(units), visible_enemies=list(enemies), visible_enemy_buildings=list(enemy_buildings), map_info=MapInfoModel(width=SIZE, height=SIZE),
                             spatial_map=spatial(SIZE, SIZE), spatial_channels=CHANNELS, economy=EconomyInfo(cash=cash))


def enemy(actor_id: int, kind: str, owner: str = THEIRS) -> UnitInfoModel:
    return UnitInfoModel(actor_id=actor_id, type=kind, owner=owner, cell_x=30, cell_y=30)


def pillbox(actor_id: int) -> BuildingInfoModel:
    return BuildingInfoModel(actor_id=actor_id, type="pbox", owner=THEIRS, cell_x=32, cell_y=32)


def guarded(strength: int, planned: tuple[Structure, ...] = ()) -> GoalBot:
    bot = GoalBot()
    bot.goals = [Defend("guard", ArmySquad(bot.intel, strength, planned), PATCH)]
    return bot


def mix(bot: GoalBot) -> dict[str, int]:
    return {unit.name: count for unit, count in bot.goals[0].squad.composition.items()}


def fielded(ours: str, theirs: str, strength: int = 8, available: tuple[str, ...] = ALLIED_ARMY, enemies: tuple[UnitInfoModel, ...] = (),
            enemy_buildings: tuple[BuildingInfoModel, ...] = ()) -> dict[str, int]:
    bot = guarded(strength)
    bot.decide(scene(ours, theirs, available=available, enemies=enemies, enemy_buildings=enemy_buildings))
    return mix(bot)


def test_the_mix_counters_the_enemy_side():
    # Requirement: with the enemy's side known the army leans on its counters: more rocket soldiers against the Soviets' heavy armour, more riflemen against the Allies' infantry,
    # and the army is always the squad's full strength.
    against_soviets, against_allies = fielded(ALLIED, SOVIET), fielded(ALLIED, ALLIED)

    assert against_soviets["rocket_soldier"] > against_allies["rocket_soldier"]
    assert against_allies["rifleman"] > against_soviets["rifleman"]
    assert sum(against_soviets.values()) == sum(against_allies.values()) == 8


def test_enemy_tanks_seen_shift_the_mix_to_anti_armour():
    # Requirement: enemy tanks that have been seen add anti-armour to the mix beyond what the enemy's side alone calls for.
    tanks = tuple(enemy(700 + index, "2tnk") for index in range(4))

    assert fielded(ALLIED, ALLIED, enemies=tanks)["rocket_soldier"] > fielded(ALLIED, ALLIED)["rocket_soldier"]


def test_enemy_aircraft_seen_bring_anti_air():
    # Requirement: the army carries no anti-air until enemy aircraft are seen; then the Soviets field flak trucks.
    helicopters = (enemy(700, "heli"), enemy(701, "heli"))

    assert "flak_truck" not in fielded(SOVIET, ALLIED, available=SOVIET_ARMY)
    assert fielded(SOVIET, ALLIED, available=SOVIET_ARMY, enemies=helicopters)["flak_truck"] >= 1


def test_known_enemy_defences_bring_artillery():
    # Requirement: when the enemy has dug in behind defences the army brings artillery to outrange them.
    assert "artillery" not in fielded(ALLIED, ALLIED)
    assert fielded(ALLIED, ALLIED, enemy_buildings=(pillbox(800), pillbox(801), pillbox(802)))["artillery"] >= 1


def test_the_mix_holds_through_small_swings_in_what_has_been_seen():
    # Requirement: the mix only changes when what has been seen moves some role a whole unit away from its share, so a sighting near a rounding boundary
    # doesn't flip the squad back and forth; a decisive shift still changes it.
    bot = guarded(8)
    skirmish = (enemy(700, "heli"), enemy(701, "heli"), enemy(702, "mh60"), enemy(703, "mh60"), enemy(704, "e3"), enemy(705, "arty"), enemy(706, "arty"), enemy(707, "arty"),
                enemy(708, "e1"), enemy(709, "e1"), enemy(710, "e1"), enemy(711, "e1"))
    bot.decide(scene(SOVIET, ALLIED, available=SOVIET_ARMY, enemies=skirmish))
    before = mix(bot)

    bot.decide(scene(SOVIET, ALLIED, tick=200, available=SOVIET_ARMY, enemies=(enemy(712, "mh60"),)))
    assert mix(bot) == before
    bot.decide(scene(SOVIET, ALLIED, tick=300, available=SOVIET_ARMY, enemies=tuple(enemy(720 + index, "heli") for index in range(4))))
    assert mix(bot)["flak_truck"] > before["flak_truck"]


def test_small_armies_still_get_a_real_mix():
    # Requirement: a small squad is one each of its most needed roles rather than several of one unit.
    assert fielded(ALLIED, SOVIET, strength=3) == {"rocket_soldier": 1, "rifleman": 1, "battle_tank": 1}
    assert fielded(ALLIED, SOVIET, strength=1) == {"rocket_soldier": 1}


def test_only_units_buildable_now_or_on_the_way_join_the_mix():
    # Requirement: the mix only counts units the bot can build now or whose prerequisites its plan is building, taking the best of those for each role;
    # units still waiting on the plan come last so they don't hold up what can be trained now.
    barracks_only = scene(ALLIED, SOVIET, available=("e1", "e3"), buildings=("tent",))
    bot = guarded(8)
    bot.decide(barracks_only)
    assert set(mix(bot)) == {"rocket_soldier", "rifleman"}

    bot = guarded(8, planned=(WAR_FACTORY,))
    bot.decide(barracks_only)
    assert set(mix(bot)) == {"rocket_soldier", "rifleman", "light_tank"}

    bot = guarded(8, planned=(WAR_FACTORY, SERVICE_DEPOT))
    assert bot.decide(barracks_only).commands == [train("e3")]
    assert list(mix(bot)) == ["rocket_soldier", "rifleman", "battle_tank"]


def test_the_mix_holds_when_nothing_is_in_reach():
    # Requirement: a balanced squad never drops to nothing while its goal runs; with its production lost and nothing planned it keeps its last mix to refill once it can.
    bot = guarded(8)
    bot.decide(scene(ALLIED, SOVIET, available=("e1", "e3"), buildings=("tent",)))
    before = mix(bot)

    bot.decide(scene(ALLIED, SOVIET, tick=200, available=()))
    assert mix(bot) == before != {}


def test_a_balanced_squad_trains_its_mix_across_the_infantry_and_vehicle_lanes():
    # Requirement: a squad following the balance trains its infantry and its vehicles side by side, each lane going to whichever of its units the squad is shortest of.
    bot = guarded(8)
    first = (UnitInfoModel(actor_id=1, type="e3", cell_x=10, cell_y=10), UnitInfoModel(actor_id=2, type="2tnk", cell_x=10, cell_y=10))

    assert bot.decide(scene(ALLIED, SOVIET, units=first, cash=5000)).commands == [train("e3"), train("2tnk")]
    assert bot.decide(scene(ALLIED, SOVIET, tick=100 + ORDER_LATENCY_TICKS, units=first, cash=5000)).commands == [train("e1"), train("arty")]


def test_intel_remembers_enemy_units_seen_in_the_last_few_minutes():
    # Requirement: enemy units stay counted for a window after they were last seen and are then forgotten; units of players who aren't enemies are never counted.
    bot = GoalBot()
    bot.decide(scene(ALLIED, SOVIET, enemies=(enemy(700, "3tnk"), enemy(701, "e1", owner="Neutral"))))

    bot.decide(scene(ALLIED, SOVIET, tick=100 + SIGHTING_WINDOW_TICKS - 1))
    assert set(bot.intel.enemy_units) == {700}
    bot.decide(scene(ALLIED, SOVIET, tick=100 + SIGHTING_WINDOW_TICKS))
    assert bot.intel.enemy_units == {}
