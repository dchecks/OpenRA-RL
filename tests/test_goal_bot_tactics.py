import base64
import math
from array import array

from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.items import BARRACKS, RIFLEMAN, WAR_FACTORY
from openra_env.bots.goal_bot.map_view import Area, distance
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.squad import Squad
from openra_env.bots.goal_bot.tactics import DEFENCE_RANGES, LONGEST_LEG, SAFETY_MARGIN, SWEEP_REACH, Battlefield, Objective
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel
from tests.test_goal_bot import CHANNELS

SIZE = 60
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
FAR_WAR_FACTORY = building(900, "weap", (50, 20))
RALLY = (15, 20)
POST = (38, 20)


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


def targets(issued: list[list[CommandModel]], actor_id: int) -> list[tuple[int, int]]:
    return [(command.target_x, command.target_y) for commands in issued for command in commands if command.actor_id == actor_id and command.action in MOVES]


def massed() -> tuple[GoalBot, Attack, dict[int, tuple[int, int]]]:
    bot, strike = striking(2)
    positions = {1: (5, 20), 2: (6, 20), 3: (5, 20), 4: (6, 20)}
    drive(bot, positions, 12, enemy_buildings=(FAR_WAR_FACTORY,))
    return bot, strike, positions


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


def test_leaders_go_one_leg_ahead_of_stragglers_at_most_and_everyone_closes_up_at_the_end():
    # Requirement: a wave gathers at the rally point first; on the march the leaders take the next leg as soon as they reach a waypoint,
    # but wait there while anyone is still more than a leg behind, and every member closes up on the last waypoint before the wave moves on.
    bot, strike = striking(2)
    known = (FAR_WAR_FACTORY,)

    assert bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), known)).commands == [move(1, RALLY), move(2, RALLY)]
    assert bot.decide(scene(200, (rifleman(1, RALLY), rifleman(2, RALLY)), known)).commands == [attack_move(1, (25, 20)), attack_move(2, (25, 20))]
    assert bot.decide(scene(300, (rifleman(1, (25, 20)), rifleman(2, (19, 20), idle=False)), known)).commands == [attack_move(1, (35, 20))]
    assert bot.decide(scene(400, (rifleman(1, (35, 20)), rifleman(2, (20, 20), idle=False)), known)).commands == []
    assert bot.decide(scene(500, (rifleman(1, (35, 20)), rifleman(2, (24, 20), idle=False)), known)).commands == [attack_move(1, (36, 20)), attack_move(2, (35, 20))]
    assert bot.decide(scene(600, (rifleman(1, (36, 20)), rifleman(2, (35, 20))), known)).commands == [attack_move(2, (36, 20))]


def test_waves_mass_at_the_forward_post_and_assault_together_once_two_waves_are_there():
    # Requirement: a wave holds at the forward post, the last safe cell POST_STANDOFF short of the enemy, instead of attacking alone; waves only merge
    # once they are actually together, and the massed front assaults as one army when it reaches two full waves' strength.
    bot, strike = striking(2)
    positions = {1: (5, 20), 2: (6, 20)}
    issued = drive(bot, positions, 8, enemy_buildings=(FAR_WAR_FACTORY,))
    assert (strike.post, [sorted(wave.squad.actor_ids) for wave in strike.waves], issued[-1]) == (POST, [[1, 2]], [])
    assert strike.front is strike.waves[0] and all(distance(cell, POST) <= 4 for cell in positions.values())

    positions.update({3: (5, 20), 4: (6, 20)})
    issued = drive(bot, positions, 3, start=300, enemy_buildings=(FAR_WAR_FACTORY,))
    assert [sorted(wave.squad.actor_ids) for wave in strike.waves] == [[1, 2], [3, 4]]
    issued += drive(bot, positions, 6, start=400, enemy_buildings=(FAR_WAR_FACTORY,))
    onward = [commands for commands in issued if any(command.target_x > POST[0] for command in commands)]
    assert [sorted(command.actor_id for command in commands) for commands in onward[:1]] == [[1, 2, 3, 4]]
    assert [sorted(wave.squad.actor_ids) for wave in strike.waves] == [[1, 2, 3, 4]]


def test_the_assault_is_made_from_within_range_of_the_target_and_outside_defence_cover():
    # Requirement: with a Tesla coil guarding the target, the army goes round its cover and attacks from a reachable cell within its own range
    # of the target outside the Tesla's cover; no leg it is ordered along passes within the Tesla's weapon range.
    bot, strike = striking(2)
    tesla = building(700, "tsla", (25, 20))
    start = {1: (5, 20), 2: (6, 20), 3: (5, 20), 4: (6, 20)}
    positions = dict(start)

    issued = drive(bot, positions, 16, enemy_buildings=(WAR_FACTORY_SEEN, tesla))

    assert first_attack(issued) == [attack(actor_id, 900) for actor_id in range(1, 5)]
    assert all(distance(cell, (30, 20)) <= RIFLE_REACH and not covered(cell, tesla) for cell in positions.values())
    assert not any(in_range(first, second, tesla) for first, second in travelled(start, issued))


def test_a_defence_covering_every_approach_is_cleared_first_by_the_whole_army():
    # Requirement: when every cell in range of the target is covered, the army takes the approach covered by the fewest, weakest defences
    # and attacks that defence first all together, never passing within range of the other defences.
    bot, strike = striking(2)
    tesla, pillbox = building(700, "tsla", (26, 20)), building(701, "pbox", (34, 20), hp=0.5)
    start = {1: (5, 20), 2: (6, 20), 3: (5, 20), 4: (6, 20)}
    positions = dict(start)

    issued = drive(bot, positions, 16, enemy_buildings=(WAR_FACTORY_SEEN, tesla, pillbox))

    assert first_attack(issued) == [attack(actor_id, 701) for actor_id in range(1, 5)]
    assert all(distance(cell, (34, 20)) <= RIFLE_REACH and not covered(cell, tesla) for cell in positions.values())
    assert not any(in_range(first, second, tesla) for first, second in travelled(start, issued))


def test_units_are_never_ordered_to_the_far_side_of_a_cliff():
    # Requirement: a target behind a cliff is attacked from a reachable cell on the army's side when one is in range; when none is,
    # no unit is ordered across and the campaign gives the target up as unreachable.
    cliff = tuple((25, y) for y in range(SIZE))
    near, far = building(900, "weap", (28, 20)), building(901, "weap", (33, 20))

    bot, strike = striking(2)
    issued = drive(bot, {1: (5, 20), 2: (6, 20), 3: (5, 20), 4: (6, 20)}, 10, enemy_buildings=(near,), walls=cliff)
    assert first_attack(issued) == [attack(actor_id, 900) for actor_id in range(1, 5)]
    assert all(cell[0] < 25 for actor_id in range(1, 5) for cell in targets(issued, actor_id))

    bot, strike = striking(2)
    issued = drive(bot, {1: (5, 20), 2: (6, 20), 3: (5, 20), 4: (6, 20)}, 10, enemy_buildings=(far,), walls=cliff)
    assert all(command.action == ActionType.MOVE and command.target_x < 25 for commands in issued for command in commands)
    assert strike.unreachable == {901}


def test_a_replacement_waits_at_the_rally_and_goes_forward_only_with_the_next_wave():
    # Requirement: a unit trained while the army is out joins the next wave forming at the rally point instead of heading for the front alone,
    # and that wave leaves as a group once it is full.
    bot, strike, positions = massed()
    positions[5] = (5, 20)
    issued = drive(bot, positions, 3, start=500, enemy_buildings=(FAR_WAR_FACTORY,))
    assert targets(issued, 5) == [RALLY]

    positions[6] = (6, 20)
    issued = drive(bot, positions, 3, start=600, enemy_buildings=(FAR_WAR_FACTORY,))
    assert (targets(issued, 5), targets(issued, 6)) == ([(25, 20), (35, 20)], [RALLY, (25, 20), (35, 20)])


def test_the_next_wave_is_trained_while_one_is_fighting():
    # Requirement: production never stops for a campaign: once a wave is fielded the goal wants a full new wave.
    bot, strike = striking(2)
    bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), (FAR_WAR_FACTORY,)))

    assert CommandModel(action=ActionType.TRAIN, item_type="e1") in bot.decide(scene(200, (rifleman(1, RALLY), rifleman(2, RALLY)), (FAR_WAR_FACTORY,), available=("e1",))).commands


def test_a_beaten_front_falls_back_to_the_forward_post_and_a_wave_on_its_way_keeps_coming_to_join_it():
    # Requirement: an army that drops below half the strength it launched with pulls back to the forward post, not home; only that army's orders change,
    # so a wave on its way keeps heading for the post, joins the survivors there, and the front holds until it is back to assault strength.
    bot, strike, positions = massed()
    positions.update({5: (5, 20), 6: (6, 20)})
    drive(bot, positions, 2, start=500, enemy_buildings=(FAR_WAR_FACTORY,))
    assert positions[5] == (25, 20)

    survivors = (rifleman(1, positions[1], idle=False, hp=0.9), rifleman(5, positions[5]), rifleman(6, positions[6]))
    assert bot.decide(scene(600, survivors, (FAR_WAR_FACTORY,))).commands == [move(1, POST), attack_move(5, (35, 20)), attack_move(6, (35, 20))]

    positions = {1: POST, 5: (35, 20), 6: (35, 20)}
    issued = drive(bot, positions, 4, start=700, enemy_buildings=(FAR_WAR_FACTORY,))
    assert [sorted(wave.squad.actor_ids) for wave in strike.waves] == [[1, 5, 6]]
    assert strike.front is strike.waves[0] and not strike.front.launched
    assert all(command.target_x <= POST[0] for commands in issued for command in commands)


def test_a_wave_beaten_on_its_way_falls_back_alone_and_leaves_the_army_attacking():
    # Requirement: a wave that drops below half strength on its way to the post falls back to the nearer of the post and the rally,
    # and that decision changes no other group's orders: the army at the front keeps attacking its target.
    bot, strike, positions = massed()
    positions.update({5: (5, 20), 6: (6, 20)})
    drive(bot, positions, 2, start=500, enemy_buildings=(FAR_WAR_FACTORY,))
    army = tuple(rifleman(actor_id, positions[actor_id], idle=False) for actor_id in range(1, 5))

    assert bot.decide(scene(600, army + (rifleman(6, (25, 20), hp=0.9),), (FAR_WAR_FACTORY,))).commands == [move(6, RALLY)]
    assert (strike.front.launched, strike.front.plan.objective.actor_id) == (True, 900)


def test_a_front_beaten_while_holding_the_forward_post_falls_back_to_the_rally():
    # Requirement: if the army holding the forward post loses half its strength there, the post is lost and it falls back to the rally point.
    bot, strike = striking(2)
    positions = {1: (5, 20), 2: (6, 20)}
    drive(bot, positions, 8, enemy_buildings=(FAR_WAR_FACTORY,))

    assert bot.decide(scene(300, (rifleman(1, POST, hp=0.9),), (FAR_WAR_FACTORY,))).commands == [move(1, (28, 20))]
    assert strike.post == RALLY


def test_the_campaign_takes_targets_in_priority_order_then_nearest_and_ends_only_when_the_base_is_gone():
    # Requirement: when its target falls the campaign locks onto the next known building, listed types first in priority order, then the nearest to the army;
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
    # Requirement: once the known buildings are gone the army sweeps the start position of the base it found, and the campaign ends when it gets there and finds it empty.
    bot, strike = striking(1)
    bot.intel.enemy_spawns = [(36, 36), (5, 35)]
    bot.decide(scene(100, (rifleman(1, (20, 20)), rifleman(2, (20, 20))), (building(902, "tent", (30, 30)),)))

    issued = drive(bot, {1: (20, 20), 2: (20, 20)}, 12, start=200, visible=((30, 30),))

    assert distance(targets(issued, 1)[-1], (36, 36)) <= SWEEP_REACH
    assert "strike" in bot.achieved


def test_units_near_home_turn_out_when_the_base_is_attacked_and_go_back_to_their_own_goals_after():
    # Requirement: with an enemy inside the home area, the base guard takes in a guard with a quiet post nearby and the strike's forming squad at its rally,
    # never a fielded wave; they gather on the guard before fighting, and once the base is clear they go back to their own posts, still in their own squads.
    bot = GoalBot()
    home, ore = Defend("guard_base", Squad({RIFLEMAN: 1}), Area((10, 50), 6)), Defend("guard_ore", Squad({RIFLEMAN: 1}), Area((20, 50), 2))
    strike = Attack("strike", Squad({RIFLEMAN: 2}), [WAR_FACTORY], bot.intel)
    bot.goals = [home, ore, strike]
    weap = building(900, "weap", (50, 40))
    rally = (22, 46)
    bot.decide(scene(100, (rifleman(1, (10, 50)), rifleman(2, (20, 50)), rifleman(3, (12, 46)), rifleman(4, (12, 46))), (weap,)))
    bot.decide(scene(200, (rifleman(1, (10, 50)), rifleman(2, (20, 50)), rifleman(3, rally), rifleman(4, rally), rifleman(5, (12, 46))), (weap,)))
    wave = (rifleman(3, rally, idle=False), rifleman(4, rally, idle=False))
    attacked = scene(300, (rifleman(1, (10, 50)), rifleman(2, (20, 50)), rifleman(5, rally)) + wave, (weap,))
    attacked.visible_enemies = [UnitInfoModel(actor_id=50, type="e1", cell_x=4, cell_y=52)]

    assert bot.decide(attacked).commands == [attack_move(1, (4, 52)), move(2, (10, 50)), move(5, (10, 50))]
    cleared = scene(400, (rifleman(1, (6, 51), idle=False), rifleman(2, (14, 50), idle=False), rifleman(5, (14, 48), idle=False)) + wave, (weap,))
    assert bot.decide(cleared).commands == [move(1, (10, 50)), move(2, (20, 50)), move(5, rally)]
    assert (ore.squad.actor_ids, strike.squad.actor_ids, [wave.squad.actor_ids for wave in strike.waves]) == ({2}, {5}, [{3, 4}])
