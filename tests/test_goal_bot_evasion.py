import base64
from array import array

from openra_env.bots.goal_bot.defend import Defend
from openra_env.bots.goal_bot.evasion import EVADE_HOLD_TICKS, EVADE_MIN_TICKS
from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.items import RIFLEMAN
from openra_env.bots.goal_bot.map_view import OrePatch
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import ActionType, AttackModel, CommandModel, MapInfoModel, OpenRAObservation, PlayerInfoModel, UnitInfoModel

SIZE = 30
CHANNELS = 9
PASSABLE_CHANNEL = 3
OURS = "Multi0"
PLAYERS = [PlayerInfoModel(internal_name=OURS, relationship="self"), PlayerInfoModel(internal_name="Multi1", relationship="enemy")]
SOLDIER = UnitInfoModel(actor_id=1, type="e1", owner=OURS, cell_x=10, cell_y=10)


def open_ground() -> str:
    values = array("f", [0.0] * (SIZE * SIZE * CHANNELS))
    for index in range(SIZE * SIZE):
        values[index * CHANNELS + PASSABLE_CHANNEL] = 1.0
    return base64.b64encode(values.tobytes()).decode("ascii")


GROUND = open_ground()


def shelled(tick: int, attacks: tuple[AttackModel, ...]) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, players=PLAYERS, units=[SOLDIER], attacks=list(attacks), map_info=MapInfoModel(width=SIZE, height=SIZE), spatial_map=GROUND, spatial_channels=CHANNELS)


def shell(lands_in: int, attacker_visible: bool = True, target_owner: str = OURS, weapon: str = "155mm") -> AttackModel:
    return AttackModel(attacker_id=90 if attacker_visible else 0, attacker_type="arty" if attacker_visible else "", attacker_cell_x=20 if attacker_visible else 0, attacker_cell_y=10 if attacker_visible else 0,
                       attacker_visible=attacker_visible, target_id=1, target_type="e1", target_owner=target_owner, target_cell_x=10, target_cell_y=10, target_visible=True, weapon=weapon,
                       impact_cell_x=10, impact_cell_y=10, lands_in_ticks=lands_in, tick=100)


def test_a_unit_steps_out_of_a_slow_shell_away_from_the_shooter():
    # Requirement: when a slow shot (artillery and the like) is aimed at one of our units, the unit moves EVADE_DISTANCE cells clear of the impact,
    # away from the shooter when it is visible; instant shots, homing missiles (which follow the unit) and shots at other players' units are ignored.
    commands = GoalBot().decide(shelled(100, (shell(40),))).commands

    assert len(commands) == 1 and commands[0].action == ActionType.MOVE and commands[0].actor_id == 1
    assert (commands[0].target_x, abs(commands[0].target_y - 10)) == (7, 3)
    assert GoalBot().decide(shelled(100, (shell(EVADE_MIN_TICKS - 1),))).commands == []
    assert GoalBot().decide(shelled(100, (shell(40, target_owner="Multi1"),))).commands == []
    assert GoalBot().decide(shelled(100, (shell(40, weapon="Maverick"),))).commands == []


def test_a_unit_dodging_isnt_ordered_back_by_its_goal_until_the_hold_ends():
    # Requirement: for EVADE_HOLD_TICKS after it starts dodging, the unit's goal can't order it back into the blast; after that the goal commands it again
    # within its usual order pacing.
    bot = GoalBot()
    bot.goals = [Defend("guard", Squad({RIFLEMAN: 1}), OrePatch([(25, 25)]))]
    bot.decide(shelled(100, (shell(40, attacker_visible=False),)))

    assert bot.decide(shelled(100 + EVADE_HOLD_TICKS - 1, ())).commands == []
    assert bot.decide(shelled(100 + EVADE_HOLD_TICKS + ORDER_LATENCY_TICKS, ())).commands == [CommandModel(action=ActionType.MOVE, actor_id=1, target_x=25, target_y=25)]
