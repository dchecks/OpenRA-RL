"""Tests for AttachedOpenRAEnvironment: a lobby game is started by a person, never by the environment."""

from unittest.mock import MagicMock, patch

from openra_env.models import ActionType, CommandModel
from openra_env.server.attached_environment import AttachedOpenRAEnvironment


def _attached_env(session_id="abc123"):
    env = AttachedOpenRAEnvironment(session_id)
    env._bridge = MagicMock()
    env._bridge.wait_for_ready = MagicMock(return_value=True)
    env._bridge.get_state = MagicMock(return_value=MagicMock(tick=0, player_faction="england", enemy_faction="russia"))
    env._process = MagicMock()
    return env


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_reset_attaches_to_the_bots_session_without_launching_openra(MockBridge, MockProcess):
    # Requirement: reset() waits for the already-running game's bridge, routed to this bot's session, and never starts or kills OpenRA.
    env = _attached_env("abc123")

    obs = env.reset()

    assert obs.tick == 0
    assert env._bridge.session_id == "abc123"
    env._bridge.wait_for_ready.assert_called_once()
    env._process.launch.assert_not_called()
    env._process.kill.assert_not_called()


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_close_leaves_the_players_game_running(MockBridge, MockProcess):
    # Requirement: closing the environment only drops the bridge connection; the person's game process is untouched.
    env = _attached_env()

    env.close()

    env._bridge.close.assert_called()
    env._process.kill.assert_not_called()


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_opponent_is_not_described_as_a_scripted_ai(MockBridge, MockProcess):
    # Requirement: the opponent in a lobby game is a person, so no built-in AI profile is used for intel.
    env = _attached_env()

    assert env._config.bot_type == "human"


def _scripted_execute(env, observations):
    sent = []

    def execute(commands):
        sent.append([(command.action, command.actor_id, command.item_type) for command in commands])
        env._last_obs = observations.pop(0)
        return {"tick": env._last_obs["tick"]}

    env._execute_commands = execute
    return sent


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_planning_starts_with_the_opening_while_the_game_runs(MockBridge, MockProcess):
    # Requirement: lobby games never pause for the LLM, so it deploys its MCV and queues the first power plant, then plans while they build.
    env = _attached_env()
    sent = _scripted_execute(env, [
        {"tick": 1, "units": [{"type": "mcv", "actor_id": 120}], "buildings": []},
        {"tick": 2, "units": [], "buildings": []},
        {"tick": 3, "units": [], "buildings": [{"type": "fact"}]},
        {"tick": 4, "units": [], "buildings": [{"type": "fact"}]},
    ])

    env._before_planning()

    assert sent[1] == [(ActionType.DEPLOY, 120, CommandModel(action=ActionType.DEPLOY).item_type)]
    assert sent[-1][0][0] == ActionType.BUILD and sent[-1][0][2] == "powr"
    assert env._pending_placements == {"powr": {"cell_x": 0, "cell_y": 0}}


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_opening_is_skipped_when_there_is_no_mcv(MockBridge, MockProcess):
    # Requirement: with no MCV (e.g. already deployed) the opening sends nothing beyond reading the game state.
    env = _attached_env()
    sent = _scripted_execute(env, [{"tick": 1, "units": [], "buildings": [{"type": "fact"}]}])

    env._before_planning()

    assert sent == [[]]
    assert env._pending_placements == {}
