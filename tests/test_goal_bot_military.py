from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.items import RIFLEMAN, WAR_FACTORY
from openra_env.bots.goal_bot.map_view import OrePatch
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.scout import Scout
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel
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


def test_defend_holds_at_its_patch_and_attacks_enemies_that_come_near():
    # Requirement: the defenders return to their ore patch when idle elsewhere, attack-move onto enemies that come within reach of it, and ignore enemies far away.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 1}), PATCH)]
    raider, far_away = UnitInfoModel(actor_id=50, type="e1", cell_x=14, cell_y=12), UnitInfoModel(actor_id=51, type="e1", cell_x=35, cell_y=35)

    assert bot.decide(scene(units=(rifleman(1, (20, 20)),), enemies=(far_away,), available=())).commands == [move(1, (10, 10))]
    assert bot.decide(scene(tick=100 + ORDER_LATENCY_TICKS, units=(rifleman(1, (18, 18), idle=False),), enemies=(raider, far_away), available=())).commands == [attack_move(1, (14, 12))]


def test_attack_gathers_a_full_squad_then_strikes_its_target_until_it_falls():
    # Requirement: the attack waits for a known target and a full squad, attack-moves to the target while it's out of sight, attacks it directly once seen,
    # and is achieved when the target is destroyed, releasing the squad.
    bot = GoalBot()
    strike = Attack("strike", Squad({RIFLEMAN: 2}), WAR_FACTORY, bot.intel)
    bot.goals = [strike]
    bot.decide(scene(tick=50, enemy_buildings=(WAR_FACTORY_SEEN,), available=()))

    assert bot.decide(scene(tick=100, units=(rifleman(1),), available=())).commands == []
    assert bot.decide(scene(tick=200, units=(rifleman(1), rifleman(2)), available=())).commands == [attack_move(1, (30, 30)), attack_move(2, (30, 30))]
    seen = scene(tick=300, units=(rifleman(1, (27, 27)), rifleman(2, (27, 28))), enemy_buildings=(WAR_FACTORY_SEEN,), visible=((30, 30),), available=())
    assert bot.decide(seen).commands == [CommandModel(action=ActionType.ATTACK, actor_id=1, target_actor_id=900), CommandModel(action=ActionType.ATTACK, actor_id=2, target_actor_id=900)]
    bot.decide(scene(tick=400, units=(rifleman(1, (28, 28)), rifleman(2, (28, 29))), visible=((30, 30),), available=()))
    assert ("strike" in bot.achieved, strike.squad.actor_ids) == (True, set())


def test_attack_advances_on_a_found_base_until_its_target_is_seen():
    # Requirement: when the enemy base has been found but the target building hasn't been seen, the full squad attack-moves on the base and locks on once the target shows.
    bot = GoalBot()
    strike = Attack("strike", Squad({RIFLEMAN: 1}), WAR_FACTORY, bot.intel)
    bot.goals = [strike]
    yard = BuildingInfoModel(actor_id=901, type="fact", owner=ENEMY, cell_x=33, cell_y=31)

    assert bot.decide(scene(units=(rifleman(1),), enemy_buildings=(yard,), available=())).commands == [attack_move(1, (33, 31))]
    arrived = scene(tick=200, units=(rifleman(1, (31, 30)),), enemy_buildings=(yard, WAR_FACTORY_SEEN), visible=((30, 30), (33, 31)), available=())
    assert bot.decide(arrived).commands == [CommandModel(action=ActionType.ATTACK, actor_id=1, target_actor_id=900)]


def test_attack_sweeps_the_enemy_base_until_its_target_is_seen():
    # Requirement: with the target still unseen, the squad moves on through the enemy base, to the enemy's start position and to known buildings out of sight, nearest first.
    bot = GoalBot()
    bot.intel.enemy_spawns = [(36, 36), (5, 35)]
    bot.goals = [Attack("strike", Squad({RIFLEMAN: 1}), WAR_FACTORY, bot.intel)]
    barracks = BuildingInfoModel(actor_id=902, type="tent", owner=ENEMY, cell_x=30, cell_y=30)

    assert bot.decide(scene(units=(rifleman(1, (20, 20)),), enemy_buildings=(barracks,), available=())).commands == [attack_move(1, (30, 30))]
    at_barracks = scene(tick=200, units=(rifleman(1, (29, 29)),), enemy_buildings=(barracks,), visible=((30, 30),), available=())
    assert bot.decide(at_barracks).commands == [attack_move(1, (36, 36))]
