import base64
import math
from array import array

from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.items import BARRACKS, RIFLEMAN, WAR_FACTORY
from openra_env.bots.goal_bot.map_view import distance
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import DEFENCE_RANGES, LONGEST_LEG, SAFETY_MARGIN, SWEEP_REACH, Battlefield, Objective
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel
from tests.test_goal_bot import CHANNELS

SIZE = 40
ENEMY = "Multi1"
PLAYERS = [PlayerInfoModel(internal_name="Multi0", relationship="self"), PlayerInfoModel(internal_name=ENEMY, relationship="enemy")]
RIFLE_RANGE = 5 * 1024
RIFLE_REACH = 5.0
MOVES = (ActionType.MOVE, ActionType.ATTACK_MOVE)


def terrain(walls: tuple[tuple[int, int], ...] = (), visible: tuple[tuple[int, int], ...] = ()) -> str:
    values = array("f", [0.0] * (SIZE * SIZE * CHANNELS))
    for y in range(SIZE):
        for x in range(SIZE):
            if (x, y) not in walls:
                values[(y * SIZE + x) * CHANNELS + 3] = 1.0
    for x, y in visible:
        values[(y * SIZE + x) * CHANNELS + 4] = 1.0
    return base64.b64encode(values.tobytes()).decode("ascii")


def rifleman(actor_id: int, cell: tuple[int, int], idle: bool = True, hp: float = 1.0) -> UnitInfoModel:
    return UnitInfoModel(actor_id=actor_id, type="e1", cell_x=cell[0], cell_y=cell[1], is_idle=idle, hp_percent=hp, attack_range=RIFLE_RANGE)


def building(actor_id: int, kind: str, cell: tuple[int, int], hp: float = 1.0) -> BuildingInfoModel:
    return BuildingInfoModel(actor_id=actor_id, type=kind, owner=ENEMY, cell_x=cell[0], cell_y=cell[1], hp_percent=hp)


WAR_FACTORY_SEEN = building(900, "weap", (30, 20))
FAR_WAR_FACTORY = building(900, "weap", (36, 20))


def scene(tick: int = 100, units: tuple[UnitInfoModel, ...] = (), enemy_buildings: tuple[BuildingInfoModel, ...] = (), visible: tuple[tuple[int, int], ...] = (),
          walls: tuple[tuple[int, int], ...] = (), available: tuple[str, ...] = ()) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, units=list(units), visible_enemy_buildings=list(enemy_buildings), players=PLAYERS, available_production=list(available),
                             map_info=MapInfoModel(width=SIZE, height=SIZE), spatial_map=terrain(walls, visible), spatial_channels=CHANNELS)


def striking(size: int, targets: tuple = (WAR_FACTORY,)) -> tuple[GoalBot, Attack]:
    bot = GoalBot()
    strike = Attack("strike", Squad({RIFLEMAN: size}), list(targets), bot.intel)
    bot.goals = [strike]
    return bot, strike


def drive(bot: GoalBot, positions: dict[int, tuple[int, int]], steps: int, start: int = 100, **world) -> list[list[CommandModel]]:
    issued = []
    for step in range(steps):
        commands = bot.decide(scene(start + step * ORDER_LATENCY_TICKS, tuple(rifleman(actor_id, cell) for actor_id, cell in positions.items()), **world)).commands
        for command in commands:
            if command.action in MOVES:
                positions[command.actor_id] = (command.target_x, command.target_y)
        issued.append(commands)
    return issued


def move(actor_id: int, cell: tuple[int, int]) -> CommandModel:
    return CommandModel(action=ActionType.MOVE, actor_id=actor_id, target_x=cell[0], target_y=cell[1])


def attack_move(actor_id: int, cell: tuple[int, int]) -> CommandModel:
    return CommandModel(action=ActionType.ATTACK_MOVE, actor_id=actor_id, target_x=cell[0], target_y=cell[1])


def attack(actor_id: int, target: int) -> CommandModel:
    return CommandModel(action=ActionType.ATTACK, actor_id=actor_id, target_actor_id=target)


def covered(cell: tuple[int, int], threat: BuildingInfoModel) -> bool:
    return distance(cell, (threat.cell_x, threat.cell_y)) <= DEFENCE_RANGES[threat.type] + SAFETY_MARGIN


def in_range(first: tuple[int, int], second: tuple[int, int], threat: BuildingInfoModel) -> bool:
    dx, dy = second[0] - first[0], second[1] - first[1]
    along = ((threat.cell_x - first[0]) * dx + (threat.cell_y - first[1]) * dy) / ((dx * dx + dy * dy) or 1)
    closest = max(0.0, min(1.0, along))
    return math.hypot(first[0] + closest * dx - threat.cell_x, first[1] + closest * dy - threat.cell_y) <= DEFENCE_RANGES[threat.type]


def travelled(start: dict[int, tuple[int, int]], issued: list[list[CommandModel]]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    positions, legs = dict(start), []
    for commands in issued:
        for command in commands:
            if command.action in MOVES:
                legs.append((positions[command.actor_id], (command.target_x, command.target_y)))
                positions[command.actor_id] = (command.target_x, command.target_y)
    return legs


def first_attack(issued: list[list[CommandModel]]) -> list[CommandModel]:
    return next(commands for commands in issued if any(command.action == ActionType.ATTACK for command in commands))


def test_routes_run_around_a_tesla_coils_range_in_short_straight_legs():
    # Requirement: a route past a Tesla coil never enters its weapon range plus safety margin when there is a way round,
    # and it is cut into waypoints no more than LONGEST_LEG apart whose straight legs never pass within the Tesla's weapon range.
    bot = GoalBot()
    tesla = building(700, "tsla", (20, 20))
    obs = scene(enemy_buildings=(tesla,))
    bot.decide(obs)
    field = Battlefield(bot.intel, obs)

    assert not any(covered(cell, tesla) for cell in field.router((5, 20)).path((35, 20)))
    legs = [(5, 20)] + field.plan((5, 20), Objective((35, 20), 2.0), RIFLE_REACH).legs
    assert all(distance(first, second) <= LONGEST_LEG for first, second in zip(legs, legs[1:]))
    assert not any(in_range(first, second, tesla) for first, second in zip(legs, legs[1:]))
    assert distance(legs[-1], (35, 20)) <= 2.0


def test_a_wave_gathers_at_the_rally_point_and_closes_up_before_each_leg():
    # Requirement: a full wave first gathers at a rally point on the way to its target, launches only once gathered,
    # and the next leg only starts when every member has closed up on the current waypoint.
    bot, strike = striking(2)
    known = (FAR_WAR_FACTORY,)

    assert bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), known)).commands == [move(1, (15, 20)), move(2, (15, 20))]
    assert bot.decide(scene(200, (rifleman(1, (15, 20)), rifleman(2, (14, 20))), known)).commands == [attack_move(1, (25, 20)), attack_move(2, (25, 20))]
    assert bot.decide(scene(300, (rifleman(1, (25, 20)), rifleman(2, (17, 20), idle=False)), known)).commands == []
    assert bot.decide(scene(400, (rifleman(1, (25, 20)), rifleman(2, (22, 20), idle=False)), known)).commands == [attack_move(1, (31, 20)), attack_move(2, (31, 20))]
    assert bot.decide(scene(500, (rifleman(1, (31, 20)), rifleman(2, (31, 21))), known)).commands == [attack(1, 900), attack(2, 900)]


def test_the_assault_is_made_from_within_range_of_the_target_and_outside_defence_cover():
    # Requirement: with a Tesla coil guarding the target, the wave goes round its cover and attacks from a reachable cell within its own range
    # of the target outside the Tesla's cover; no leg it is ordered along passes within the Tesla's weapon range.
    bot, strike = striking(2)
    tesla = building(700, "tsla", (25, 20))
    start = {1: (5, 20), 2: (6, 20)}
    positions = dict(start)

    issued = drive(bot, positions, 12, enemy_buildings=(WAR_FACTORY_SEEN, tesla))

    assert first_attack(issued) == [attack(1, 900), attack(2, 900)]
    assert all(distance(cell, (30, 20)) <= RIFLE_REACH and not covered(cell, tesla) for cell in positions.values())
    assert not any(in_range(first, second, tesla) for first, second in travelled(start, issued))


def test_a_defence_covering_every_approach_is_cleared_first_by_the_whole_wave():
    # Requirement: when every cell in range of the target is covered, the wave takes the approach covered by the fewest, weakest defences
    # and attacks that defence first with the whole wave, never passing within range of the other defences.
    bot, strike = striking(2)
    tesla, pillbox = building(700, "tsla", (26, 20)), building(701, "pbox", (34, 20), hp=0.5)
    known = (WAR_FACTORY_SEEN, tesla, pillbox)
    start = {1: (5, 20), 2: (6, 20)}
    positions = dict(start)

    issued = drive(bot, positions, 12, enemy_buildings=known)

    assert first_attack(issued) == [attack(1, 701), attack(2, 701)]
    assert all(distance(cell, (34, 20)) <= RIFLE_REACH and not covered(cell, tesla) for cell in positions.values())
    assert not any(in_range(first, second, tesla) for first, second in travelled(start, issued))


def test_units_are_never_ordered_to_the_far_side_of_a_cliff():
    # Requirement: a target behind a cliff is attacked from a reachable cell on the squad's side when one is in range; when none is,
    # no unit is ordered across and the campaign gives the target up as unreachable.
    cliff = tuple((25, y) for y in range(SIZE))
    near, far = building(900, "weap", (28, 20)), building(901, "weap", (33, 20))

    bot, strike = striking(2)
    issued = drive(bot, {1: (5, 20), 2: (6, 20)}, 4, enemy_buildings=(near,), walls=cliff)
    assert first_attack(issued) == [attack(1, 900), attack(2, 900)]
    assert all(cell[0] < 25 for commands in issued for cell in [(command.target_x, command.target_y) for command in commands if command.action in MOVES])

    bot, strike = striking(2)
    issued = drive(bot, {1: (5, 20), 2: (6, 20)}, 4, enemy_buildings=(far,), walls=cliff)
    assert all(command.action == ActionType.MOVE and command.target_x < 25 for commands in issued for command in commands)
    assert strike.unreachable == {901}


def test_a_replacement_waits_at_the_rally_and_goes_forward_only_with_the_next_wave():
    # Requirement: a unit trained while a wave is out joins the next wave forming at the rally point instead of heading for the front alone,
    # and that wave launches as a group once it is full.
    bot, strike = striking(2)
    known = (FAR_WAR_FACTORY,)
    bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), known))
    bot.decide(scene(200, (rifleman(1, (15, 20)), rifleman(2, (14, 20))), known))

    assert bot.decide(scene(300, (rifleman(1, (25, 20)), rifleman(2, (25, 20)), rifleman(3, (5, 20))), known)).commands == [move(3, (15, 20)), attack_move(1, (31, 20)), attack_move(2, (31, 20))]
    fighting = (rifleman(1, (31, 20), idle=False), rifleman(2, (31, 20), idle=False))
    assert bot.decide(scene(400, fighting + (rifleman(3, (15, 20)),), known)).commands == [attack(1, 900), attack(2, 900)]
    assert bot.decide(scene(500, fighting + (rifleman(3, (15, 20)), rifleman(4, (14, 20))), known)).commands == [attack_move(3, (25, 20)), attack_move(4, (25, 20))]
    assert [sorted(wave.squad.actor_ids) for wave in strike.waves] == [[1, 2], [3, 4]]


def test_the_next_wave_is_trained_while_one_is_fighting():
    # Requirement: production never stops for a campaign: once a wave is fielded the goal wants a full new wave.
    bot, strike = striking(2)
    bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), (FAR_WAR_FACTORY,)))

    assert CommandModel(action=ActionType.TRAIN, item_type="e1") in bot.decide(scene(200, (rifleman(1, (15, 20)), rifleman(2, (14, 20))), (FAR_WAR_FACTORY,), available=("e1",))).commands


def test_a_wave_below_half_strength_falls_back_to_staging_and_relaunches_with_the_next_wave():
    # Requirement: a wave that drops below half the strength it launched with pulls back to its staging point; the next wave travels there as a group,
    # the survivors take it in, and the combined wave relaunches.
    bot, strike = striking(2)
    known = (FAR_WAR_FACTORY,)
    bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), known))
    bot.decide(scene(200, (rifleman(1, (15, 20)), rifleman(2, (15, 20))), known))
    bot.decide(scene(300, (rifleman(1, (25, 20)), rifleman(2, (25, 20))), known))
    bot.decide(scene(400, (rifleman(1, (31, 20)), rifleman(2, (31, 20))), known))
    survivor = rifleman(1, (32, 20), idle=False, hp=0.9)

    assert bot.decide(scene(500, (survivor, rifleman(3, (5, 20))), known)).commands == [move(3, (15, 20)), move(1, (31, 20))]
    survivor = rifleman(1, (31, 20), hp=0.9)
    assert bot.decide(scene(600, (survivor, rifleman(3, (15, 20)), rifleman(4, (15, 20))), known)).commands == [attack_move(3, (25, 20)), attack_move(4, (25, 20))]
    assert bot.decide(scene(700, (survivor, rifleman(3, (25, 20)), rifleman(4, (25, 20))), known)).commands == [attack_move(3, (29, 20)), attack_move(4, (29, 20))]
    bot.decide(scene(800, (survivor, rifleman(3, (29, 20)), rifleman(4, (29, 20))), known))
    assert [sorted(wave.squad.actor_ids) for wave in strike.waves] == [[1, 3, 4]]
    assert bot.decide(scene(900, (survivor, rifleman(3, (29, 20)), rifleman(4, (29, 20))), known)).commands == [attack(1, 900), attack(3, 900), attack(4, 900)]


def test_the_campaign_takes_targets_in_priority_order_then_nearest_and_ends_only_when_the_base_is_gone():
    # Requirement: when its target falls the campaign locks onto the next known building, listed types first in priority order, then the nearest to the squad;
    # it is achieved only when no known enemy building is left and the enemy start position has been seen empty.
    bot, strike = striking(2, (WAR_FACTORY, BARRACKS))
    weap, tent, power, silo = building(900, "weap", (30, 10)), building(901, "tent", (20, 30)), building(902, "powr", (10, 30)), building(903, "silo", (35, 35))
    squad = (rifleman(1, (38, 38)), rifleman(2, (38, 38)))

    bot.decide(scene(100, squad, (weap, tent, power, silo)))
    assert strike.target_id == 900
    bot.decide(scene(200, squad, (tent, power, silo), visible=((30, 10),)))
    assert strike.target_id == 901
    bot.decide(scene(300, squad, (power, silo), visible=((20, 30),)))
    assert strike.target_id == 903
    bot.decide(scene(400, squad, (power,), visible=((35, 35),)))
    assert strike.target_id == 902
    bot.decide(scene(500, squad, visible=((10, 30),)))
    assert "strike" not in bot.achieved
    bot.decide(scene(600, squad, visible=((30, 10),)))
    assert ("strike" in bot.achieved, strike.squads()[0].actor_ids, [wave.squad.actor_ids for wave in strike.waves]) == (True, set(), [set()])


def test_with_no_building_left_in_sight_the_campaign_sweeps_the_enemy_start_position():
    # Requirement: once the known buildings are gone the wave sweeps the start position of the base it found, and the campaign ends when it gets there and finds it empty.
    bot, strike = striking(1)
    bot.intel.enemy_spawns = [(36, 36), (5, 35)]
    bot.decide(scene(100, (rifleman(1, (20, 20)),), (building(902, "tent", (30, 30)),)))

    issued = drive(bot, {1: (20, 20)}, 8, start=200, visible=((30, 30),))

    assert distance([cell for commands in issued for cell in [(command.target_x, command.target_y) for command in commands]][-1], (36, 36)) <= SWEEP_REACH
    assert "strike" in bot.achieved
