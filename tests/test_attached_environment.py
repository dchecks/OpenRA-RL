"""Tests for AttachedOpenRAEnvironment: a lobby game is started by a person, never by the environment."""

from unittest.mock import MagicMock, patch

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
