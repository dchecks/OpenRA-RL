import base64
import math
from array import array

from openra_env.bots.goal_bot.attack import Attack
from openra_env.bots.goal_bot.defend import Defend, Garrison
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


def massing() -> tuple[GoalBot, Attack, dict[int, tuple[int, int]]]:
    bot, strike = striking(2)
    positions = {1: (5, 20), 2: (6, 20)}
    drive(bot, positions, 4, enemy_buildings=(FAR_WAR_FACTORY,))
    positions.update({3: (5, 20), 4: (6, 20)})
    drive(bot, positions, 2, start=300, enemy_buildings=(FAR_WAR_FACTORY,))
    return bot, strike, positions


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
    # Requirement: on the march the leaders take the next leg as soon as they reach a waypoint, but wait there while anyone is still more than a leg behind,
    # and every member closes up on the last waypoint before the army moves on.
    bot, strike, positions = massing()
    known = (FAR_WAR_FACTORY,)
    leaders, lagging = (1, 2), (3, 4)

    def army(lead: tuple[int, int], lag: tuple[int, int], lag_idle: bool = False) -> tuple[UnitInfoModel, ...]:
        return tuple(rifleman(actor_id, lead) for actor_id in leaders) + tuple(rifleman(actor_id, lag, idle=lag_idle) for actor_id in lagging)

    assert bot.decide(scene(350, army(RALLY, RALLY, True), known)).commands == [attack_move(actor_id, (25, 20)) for actor_id in range(1, 5)]
    assert bot.decide(scene(375, army((25, 20), (19, 20)), known)).commands == [attack_move(actor_id, (35, 20)) for actor_id in leaders]
    assert bot.decide(scene(400, army((35, 20), (20, 20)), known)).commands == []
    assert bot.decide(scene(425, army((35, 20), (24, 20)), known)).commands == [attack_move(actor_id, (36, 20)) for actor_id in leaders] + [attack_move(actor_id, (35, 20)) for actor_id in lagging]
    assert bot.decide(scene(450, army((36, 20), (35, 20), True), known)).commands == [attack_move(actor_id, (36, 20)) for actor_id in lagging]


def test_waves_mass_at_the_rally_and_march_out_as_one_army_once_two_waves_are_there():
    # Requirement: a formed wave stays at the rally point, inside the base, and joins the group massing there; the army marches out only at two full waves'
    # strength, closes up at the forward post, POST_STANDOFF short of the enemy, without waiting there, and then assaults all together.
    bot, strike = striking(2)
    positions = {1: (5, 20), 2: (6, 20)}
    issued = drive(bot, positions, 4, enemy_buildings=(FAR_WAR_FACTORY,))
    assert (issued[1:], positions, strike.post, strike.waves[0].launched) == ([[], [], []], {1: RALLY, 2: RALLY}, POST, False)

    positions.update({3: (5, 20), 4: (6, 20)})
    issued = drive(bot, positions, 9, start=300, enemy_buildings=(FAR_WAR_FACTORY,))
    marching = [commands for commands in issued if any(command.target_x > RALLY[0] for command in commands)]
    assert [sorted(command.actor_id for command in commands) for commands in marching[:1]] == [[1, 2, 3, 4]]
    assert targets(issued, 1) == [(25, 20), (35, 20), (36, 20), (45, 20)]
    assert first_attack(issued) == [attack(actor_id, 900) for actor_id in range(1, 5)]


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


def test_while_the_army_is_out_new_waves_mass_at_the_rally_instead_of_trickling_forward():
    # Requirement: units trained while the army is out form the next wave at the rally point and stay there massing for the next push.
    bot, strike, positions = massed()
    positions.update({5: (5, 20), 6: (6, 20)})

    issued = drive(bot, positions, 4, start=500, enemy_buildings=(FAR_WAR_FACTORY,))

    assert (targets(issued, 5), targets(issued, 6), [wave.launched for wave in strike.waves]) == ([RALLY], [RALLY], [True, False])


def test_a_second_army_marches_out_when_the_first_is_winning_and_the_rally_reaches_assault_strength():
    # Requirement: while the army in the field is above half strength, the group massed at the rally goes out as one group once it reaches assault strength.
    bot, strike, positions = massed()
    positions.update({5: (5, 20), 6: (6, 20), 7: (5, 20), 8: (6, 20)})

    issued = drive(bot, positions, 5, start=500, enemy_buildings=(FAR_WAR_FACTORY,))

    marching = [commands for commands in issued if any(command.actor_id > 4 and command.target_x > RALLY[0] for command in commands)]
    assert [sorted(command.actor_id for command in commands if command.actor_id > 4) for commands in marching[:1]] == [[5, 6, 7, 8]]


def test_the_next_wave_is_trained_while_one_is_fighting():
    # Requirement: production never stops for a campaign: once a wave is fielded the goal wants a full new wave.
    bot, strike = striking(2)
    bot.decide(scene(100, (rifleman(1, (5, 20)), rifleman(2, (6, 20))), (FAR_WAR_FACTORY,)))

    assert CommandModel(action=ActionType.TRAIN, item_type="e1") in bot.decide(scene(200, (rifleman(1, RALLY), rifleman(2, RALLY)), (FAR_WAR_FACTORY,), available=("e1",))).commands


def test_a_beaten_army_falls_back_to_the_rally_and_regroups_with_the_waves_massing_there():
    # Requirement: an army that drops below half the strength it launched with pulls back to the rally point, not the forward post; only its own orders change,
    # so the wave massing at the rally holds, and the survivors join it there and wait until the group is back to assault strength.
    bot, strike, positions = massed()
    positions.update({5: (5, 20), 6: (6, 20)})
    drive(bot, positions, 2, start=500, enemy_buildings=(FAR_WAR_FACTORY,))
    massing = (rifleman(5, RALLY), rifleman(6, RALLY))

    assert bot.decide(scene(600, (rifleman(1, (45, 20), idle=False, hp=0.9),) + massing, (FAR_WAR_FACTORY,))).commands == [move(1, (35, 20))]
    issued = drive(bot, {1: (35, 20), 5: RALLY, 6: RALLY}, 4, start=700, enemy_buildings=(FAR_WAR_FACTORY,))
    assert ([sorted(wave.squad.actor_ids) for wave in strike.waves], strike.waves[0].launched) == ([[1, 5, 6]], False)
    assert (targets(issued, 1)[-1], targets(issued, 5) + targets(issued, 6)) == (RALLY, [])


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
    # Requirement: with an enemy inside the home area, the base guard takes in a guard with a quiet post nearby and the strike's waves massing at the rally,
    # never an army that has marched out; they gather on the guard before fighting, and once the base is clear they go back to their own posts, still in their own squads.
    bot = GoalBot()
    home, ore = Defend("guard_base", Squad({RIFLEMAN: 1}), Area((10, 50), 6)), Defend("guard_ore", Squad({RIFLEMAN: 1}), Area((20, 50), 2))
    strike = Attack("strike", Squad({RIFLEMAN: 1}), [WAR_FACTORY], bot.intel)
    bot.goals = [home, ore, strike]
    weap = building(900, "weap", (50, 40))
    rally = (22, 46)
    guards = (rifleman(1, (10, 50)), rifleman(2, (20, 50)))
    bot.decide(scene(100, guards + (rifleman(3, (12, 46)),), (weap,)))
    bot.decide(scene(200, guards + (rifleman(3, rally), rifleman(4, (12, 46))), (weap,)))
    bot.decide(scene(300, guards + (rifleman(3, rally), rifleman(4, rally)), (weap,)))
    bot.decide(scene(400, guards + (rifleman(3, rally), rifleman(4, rally)), (weap,)))
    army = (rifleman(3, rally, idle=False), rifleman(4, rally, idle=False))
    bot.decide(scene(500, guards + army + (rifleman(5, (12, 46)),), (weap,)))
    attacked = scene(600, guards + army + (rifleman(5, rally),), (weap,))
    attacked.visible_enemies = [UnitInfoModel(actor_id=50, type="e1", cell_x=4, cell_y=52)]

    assert bot.decide(attacked).commands == [attack_move(1, (4, 52)), move(2, (10, 50)), move(5, (10, 50))]
    cleared = scene(700, (rifleman(1, (6, 51), idle=False), rifleman(2, (14, 50), idle=False), rifleman(5, (14, 48), idle=False)) + army, (weap,))
    assert bot.decide(cleared).commands == [move(1, (10, 50)), move(2, (20, 50)), move(5, rally)]
    assert (ore.squad.actor_ids, [(wave.squad.actor_ids, wave.launched) for wave in strike.waves]) == ({2}, [({3, 4}, True), ({5}, False)])


def test_a_worn_army_still_marches_out_once_it_has_most_of_two_waves_strength():
    # Requirement: the massed group marches out when its summed health reaches 80% of two full waves, so a full but slightly damaged army doesn't sit at the rally for good,
    # while one that has lost a whole unit's worth more holds on.
    bot, strike, positions = massing()
    worn = tuple(rifleman(actor_id, RALLY, hp=0.85) for actor_id in range(1, 5))

    assert bot.decide(scene(350, worn[:3] + (rifleman(4, RALLY, hp=0.3),), (FAR_WAR_FACTORY,))).commands == []
    assert bot.decide(scene(375, worn, (FAR_WAR_FACTORY,))).commands == [attack_move(actor_id, (25, 20)) for actor_id in range(1, 5)]


def test_a_garrison_hit_by_an_unseen_attacker_calls_out_help_and_searches_beyond_the_building_until_the_hits_stop():
    # Requirement: with a building in the base losing health and no attacker in sight, like artillery firing from the fog, the garrison turns out the units near home
    # and sends its group to the far side of the building hit last, away from home; once the hits have stopped for a while and nothing is in sight it returns to post.
    bot = GoalBot()
    garrison = Garrison("guard_base", Squad({RIFLEMAN: 2}), Area((10, 30), 4), bot.intel)
    ore = Defend("guard_ore", Squad({RIFLEMAN: 1}), Area((14, 36), 2))
    bot.goals = [garrison, ore]
    guards = (rifleman(1, (10, 30)), rifleman(2, (11, 30)), rifleman(3, (14, 36)))
    base = [BuildingInfoModel(actor_id=600, type="fact", cell_x=10, cell_y=30), BuildingInfoModel(actor_id=601, type="powr", cell_x=16, cell_y=30)]
    calm = scene(100, guards)
    calm.buildings = base
    bot.decide(calm)
    shelled = scene(200, guards)
    shelled.buildings = [base[0], base[1].model_copy(update={"hp_percent": 0.9})]

    assert bot.decide(shelled).commands == [attack_move(1, (24, 30)), attack_move(2, (24, 30)), move(3, (10, 30))]
    quiet = scene(500, (rifleman(1, (20, 30), idle=False), rifleman(2, (20, 30), idle=False), rifleman(3, (11, 31))))
    quiet.buildings = shelled.buildings
    assert bot.decide(quiet).commands == [move(1, (10, 30)), move(2, (10, 30)), move(3, (14, 36))]

