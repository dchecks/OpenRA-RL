from openra_env.bots.goal_bot.air_defence import AIR_DEFENCES, AirDefence
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.items import AIR_DEFENCE, RIFLEMAN, ROCKET_SOLDIER, Structure
from openra_env.bots.goal_bot.map_view import OrePatch
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.scout import Scout
from openra_env.bots.goal_bot.sites import Sites
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, EconomyInfo, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel
from tests.test_goal_bot import CHANNELS, spatial

SIZE = 40
ENEMY = "Multi1"
PLAYERS = [PlayerInfoModel(internal_name="Multi0", relationship="self"), PlayerInfoModel(internal_name=ENEMY, relationship="enemy")]
PATCH = OrePatch([(10, 10)])
WAR_FACTORY_SEEN = BuildingInfoModel(actor_id=900, type="weap", owner=ENEMY, cell_x=30, cell_y=30)


def rifleman(actor_id: int, cell: tuple[int, int] = (10, 10), idle: bool = True) -> UnitInfoModel:
    return UnitInfoModel(actor_id=actor_id, type="e1", cell_x=cell[0], cell_y=cell[1], is_idle=idle)


def scene(tick: int = 100, units: tuple[UnitInfoModel, ...] = (), enemy_buildings: tuple[BuildingInfoModel, ...] = (), enemies: tuple[UnitInfoModel, ...] = (),
          explored: tuple[tuple[int, int], ...] = (), visible: tuple[tuple[int, int], ...] = (), available: tuple[str, ...] = ("e1",)) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, units=list(units), visible_enemy_buildings=list(enemy_buildings), visible_enemies=list(enemies), players=PLAYERS,
                             available_production=list(available), map_info=MapInfoModel(width=SIZE, height=SIZE), spatial_map=spatial(SIZE, SIZE, explored=explored, visible=visible),
                             spatial_channels=CHANNELS)


def move(actor_id: int, cell: tuple[int, int]) -> CommandModel:
    return CommandModel(action=ActionType.MOVE, actor_id=actor_id, target_x=cell[0], target_y=cell[1])


def attack_move(actor_id: int, cell: tuple[int, int]) -> CommandModel:
    return CommandModel(action=ActionType.ATTACK_MOVE, actor_id=actor_id, target_x=cell[0], target_y=cell[1])


def test_squads_enlist_free_units_in_goal_priority_and_train_what_is_missing():
    # Requirement: each unit serves one goal; goals take free units of their squad's type in priority order, and a goal still short trains the rest.
    bot = GoalBot()
    first, second = Defend("first", Squad({RIFLEMAN: 2}), PATCH), Defend("second", Squad({RIFLEMAN: 2}), PATCH)
    bot.goals = [first, second]

    assert bot.decide(scene(units=(rifleman(1), rifleman(2), rifleman(3)))).commands == [CommandModel(action=ActionType.TRAIN, item_type="e1")]
    assert (first.squad.actor_ids, second.squad.actor_ids) == ({1, 2}, {3})


def test_a_lost_unit_leaves_its_squad_and_a_replacement_is_trained():
    # Requirement: a squad member that dies is dropped from the squad, and the goal trains a replacement.
    bot = GoalBot()
    guard = Defend("guard", Squad({RIFLEMAN: 2}), PATCH)
    bot.goals = [guard]
    bot.decide(scene(units=(rifleman(1), rifleman(2)), available=()))

    assert bot.decide(scene(tick=200, units=(rifleman(2),))).commands == [CommandModel(action=ActionType.TRAIN, item_type="e1")]
    assert guard.squad.actor_ids == {2}


def test_scout_heads_for_the_nearest_unexplored_enemy_start_then_moves_on():
    # Requirement: the scout visits enemy start positions nearest first, and heads for the next as soon as the current one is explored.
    bot = GoalBot()
    bot.intel.enemy_spawns = [(30, 30), (5, 30)]
    bot.goals = [Scout("scout", Squad({RIFLEMAN: 1}), bot.intel)]

    assert bot.decide(scene(units=(rifleman(1, (5, 5)),), available=())).commands == [move(1, (5, 30))]
    assert bot.decide(scene(tick=100 + ORDER_LATENCY_TICKS, units=(rifleman(1, (5, 28), idle=False),), explored=((5, 30),), available=())).commands == [move(1, (30, 30))]


def test_scouting_ends_once_every_enemy_base_is_seen_and_the_scout_is_released():
    # Requirement: the scout goal is achieved when a building of every enemy player has been seen; its scout then serves no goal.
    bot = GoalBot()
    bot.intel.enemy_spawns = [(30, 30)]
    scout = Scout("scout", Squad({RIFLEMAN: 1}), bot.intel)
    bot.goals = [scout]
    bot.decide(scene(units=(rifleman(1, (5, 5)),), available=()))

    assert bot.decide(scene(tick=200, units=(rifleman(1, (28, 28)),), enemy_buildings=(WAR_FACTORY_SEEN,), available=())).commands == []
    assert (bot.intel.enemy_bases, scout.squad.actor_ids) == ({ENEMY: (30, 30)}, set())


def test_intel_remembers_enemy_buildings_under_fog_and_forgets_destroyed_ones():
    # Requirement: an enemy building stays known after it drops into the fog, and is forgotten once its cell is in view again without it.
    bot = GoalBot()

    bot.decide(scene(enemy_buildings=(WAR_FACTORY_SEEN,)))
    bot.decide(scene(tick=200))
    assert set(bot.intel.enemy_buildings) == {900}
    bot.decide(scene(tick=300, visible=((30, 30),)))
    assert bot.intel.enemy_buildings == {}


def test_defenders_engage_together_from_their_post_and_a_newcomer_joins_them_before_fighting():
    # Requirement: defenders hold their post and ignore enemies far away; with an enemy in reach the members at the post attack-move onto it together,
    # while a member still on its way keeps heading for the group and only engages once it has joined it, never charging in alone.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 3}), PATCH)]
    raider, far_away = UnitInfoModel(actor_id=50, type="e1", cell_x=14, cell_y=12), UnitInfoModel(actor_id=51, type="e1", cell_x=35, cell_y=35)
    at_post = (rifleman(1, (10, 10)), rifleman(2, (11, 10)))

    assert bot.decide(scene(units=at_post + (rifleman(3, (20, 20)),), enemies=(far_away,), available=())).commands == [move(3, (10, 10))]
    assert bot.decide(scene(tick=125, units=at_post + (rifleman(3, (18, 18), idle=False),), enemies=(raider, far_away), available=())).commands == [attack_move(1, (14, 12)), attack_move(2, (14, 12))]
    fighting = (rifleman(1, (13, 12), idle=False), rifleman(2, (13, 12), idle=False))
    assert bot.decide(scene(tick=150, units=fighting + (rifleman(3, (16, 16), idle=False),), enemies=(raider,), available=())).commands == [move(3, (13, 12))]
    assert bot.decide(scene(tick=175, units=fighting + (rifleman(3, (14, 14), idle=False),), enemies=(raider,), available=())).commands == [attack_move(3, (14, 12))]


def test_defenders_return_to_their_post_as_soon_as_a_threat_disappears():
    # Requirement: a threat that drops out of sight, like a stealth tank cloaking again, is not chased; every defender heads back to its post at once.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 2}), PATCH)]
    stealth_tank = UnitInfoModel(actor_id=50, type="stnk", cell_x=14, cell_y=12)

    bot.decide(scene(units=(rifleman(1, (10, 10)), rifleman(2, (11, 10))), enemies=(stealth_tank,), available=()))
    assert bot.decide(scene(tick=125, units=(rifleman(1, (13, 12), idle=False), rifleman(2, (14, 13), idle=False)), available=())).commands == [move(1, (10, 10)), move(2, (10, 10))]


def test_only_defenders_that_can_hit_aircraft_go_after_them():
    # Requirement: units whose weapons can't reach aircraft stay on post against a helicopter while the rocket soldier engages it;
    # with a ground raider there too, the ground-only units take the raider.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 1, ROCKET_SOLDIER: 1}), PATCH)]
    squad = (rifleman(1, (10, 10)), UnitInfoModel(actor_id=2, type="e3", cell_x=10, cell_y=10, is_idle=True))
    helicopter, raider = UnitInfoModel(actor_id=50, type="heli", cell_x=13, cell_y=13), UnitInfoModel(actor_id=51, type="e1", cell_x=14, cell_y=12)

    assert bot.decide(scene(units=squad, enemies=(helicopter,), available=())).commands == [attack_move(2, (13, 13))]
    engaging = (rifleman(1, (10, 10)), UnitInfoModel(actor_id=2, type="e3", cell_x=12, cell_y=12, is_idle=False))
    assert bot.decide(scene(tick=125, units=engaging, enemies=(helicopter, raider), available=())).commands == [attack_move(1, (14, 12))]


class CellsDesign:

    def site(self, item: Structure) -> tuple[int, int] | None:
        return (5, 5)


def test_air_defences_go_up_at_the_core_once_enemy_aircraft_are_seen():
    # Requirement: no air defence is built until an enemy aircraft has been seen; from then on AIR_DEFENCES of them are kept, the best the faction can build.
    bot = GoalBot()
    air = AirDefence("air_defence", Sites(CellsDesign(), AIR_DEFENCE), bot.intel)
    bot.goals = [air]
    helicopter = UnitInfoModel(actor_id=80, type="heli", owner=ENEMY, cell_x=20, cell_y=20)

    powered = EconomyInfo(power_provided=100)

    assert bot.decide(scene(available=("agun",)).model_copy(update={"economy": powered})).commands == []
    assert bot.decide(scene(tick=200, enemies=(helicopter,), available=("agun",)).model_copy(update={"economy": powered})).commands == [CommandModel(action=ActionType.BUILD, item_type="agun")]
    assert air.wanted() == AIR_DEFENCES


def test_an_enemy_whose_weapon_reaches_what_the_guard_protects_is_engaged_even_from_outside_its_radius():
    # Requirement: artillery shelling a building inside the guarded area from beyond the guard radius is a threat, and the defenders close on it as a group;
    # an enemy out of range of everything they protect is left alone.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 2}), PATCH)]
    artillery = UnitInfoModel(actor_id=50, type="arty", cell_x=27, cell_y=10, attack_range=12 * 1024)
    tank = UnitInfoModel(actor_id=51, type="2tnk", cell_x=35, cell_y=35, attack_range=4864)
    obs = scene(units=(rifleman(1, (10, 10)), rifleman(2, (11, 10))), enemies=(artillery, tank), available=())
    obs.buildings = [BuildingInfoModel(actor_id=600, type="powr", cell_x=16, cell_y=10)]

    assert bot.decide(obs).commands == [attack_move(1, (27, 10)), attack_move(2, (27, 10))]

