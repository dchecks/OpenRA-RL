"""Tests for AttachedOpenRAEnvironment: a lobby game is started by a person, never by the environment."""

import base64
import struct
from unittest.mock import MagicMock, patch

from openenv.core.env_server.serialization import serialize_observation

from openra_env.client import OpenRAEnv
from openra_env.generated import rl_bridge_pb2
from openra_env.models import ActionType, AttackModel, CommandModel, PlayerInfoModel, SpawnPointModel
from openra_env.server.attached_environment import AttachedOpenRAEnvironment


def _first_look(visible_enemy_building=False):
    obs = rl_bridge_pb2.GameObservation(tick=1)
    obs.map_info.width = 64
    obs.map_info.height = 64
    obs.map_info.map_name = "Test Map"
    obs.units.add(actor_id=120, type="mcv", cell_x=10, cell_y=12, owner="Multi1")
    obs.players.add(name="LLM (test-model)", internal_name="Multi1", team=0, faction="england", relationship="self", is_bot=True)
    obs.players.add(name="Normal AI", internal_name="Multi0", team=0, faction="Random", relationship="enemy", is_bot=True)
    if visible_enemy_building:
        obs.visible_enemy_buildings.add(actor_id=300, type="fact", cell_x=50, cell_y=52, owner="Multi0")
    return obs


def _attached_env(session_id="abc123", visible_enemy_building=False):
    env = AttachedOpenRAEnvironment(session_id)
    env._bridge = MagicMock()
    env._bridge.wait_for_ready = MagicMock(return_value=True)
    env._bridge.get_state = MagicMock(return_value=MagicMock(tick=0, player_faction="england", enemy_faction="russia"))
    env._bridge.observe = MagicMock(return_value=_first_look(visible_enemy_building))
    env._process = MagicMock()
    return env


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_reset_attaches_to_the_bots_session_without_launching_openra(MockBridge, MockProcess):
    # Requirement: reset() waits for the already-running game's bridge, routed to this bot's session, and never starts or kills OpenRA.
    env = _attached_env("abc123")

    obs = env.reset()

    assert obs.tick == 1
    assert env._bridge.session_id == "abc123"
    env._bridge.wait_for_ready.assert_called_once()
    env._process.launch.assert_not_called()
    env._process.kill.assert_not_called()


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_bot_observation_carries_players_with_their_side(MockBridge, MockProcess):
    # Requirement: the observation a lobby bot receives lists the players; its own faction has a side, an enemy still on the random placeholder has none.
    env = _attached_env()

    result = OpenRAEnv(base_url="http://localhost:8000")._parse_result(serialize_observation(env.reset()))

    assert result.observation.players == [
        PlayerInfoModel(name="LLM (test-model)", internal_name="Multi1", team=0, faction="england", side="allied", relationship="self", is_bot=True),
        PlayerInfoModel(name="Normal AI", internal_name="Multi0", team=0, faction="Random", side="", relationship="enemy", is_bot=True),
    ]


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_bot_observation_carries_spawn_points_and_earned_credits(MockBridge, MockProcess):
    # Requirement: the observation a lobby bot receives carries every spawn point on the map and its earned credits.
    env = _attached_env()
    first_look = _first_look()
    first_look.map_info.spawn_points.add(x=10, y=12)
    first_look.map_info.spawn_points.add(x=50, y=52)
    first_look.economy.earned = 750
    env._bridge.observe.return_value = first_look

    result = OpenRAEnv(base_url="http://localhost:8000")._parse_result(serialize_observation(env.reset()))

    assert result.observation.map_info.spawn_points == [SpawnPointModel(cell_x=10, cell_y=12), SpawnPointModel(cell_x=50, cell_y=52)]
    assert result.observation.economy.earned == 750


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_bot_observation_carries_attacks_with_hidden_attackers_left_empty(MockBridge, MockProcess):
    # Requirement: a lobby bot sees the shots fired at its units as soon as they are fired, with the impact cell and time to impact; a shooter it cannot see stays empty.
    env = _attached_env()
    first_look = _first_look()
    first_look.attacks.add(target_id=120, target_type="mcv", target_owner="Multi1", target_x=10, target_y=12, target_visible=True, weapon="155mm", impact_x=10, impact_y=12, lands_in_ticks=18, tick=1)
    env._bridge.observe.return_value = first_look

    result = OpenRAEnv(base_url="http://localhost:8000")._parse_result(serialize_observation(env.reset()))

    assert result.observation.attacks == [
        AttackModel(target_id=120, target_type="mcv", target_owner="Multi1", target_cell_x=10, target_cell_y=12, target_visible=True, weapon="155mm", impact_cell_x=10, impact_cell_y=12, lands_in_ticks=18, tick=1),
    ]


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_bot_observation_carries_third_party_attacks_with_both_owners(MockBridge, MockProcess):
    # Requirement: a lobby bot sees fights between other players it can see, with both owners filled in so it can tell who is harming whom.
    env = _attached_env()
    first_look = _first_look()
    first_look.attacks.add(attacker_id=300, attacker_type="2tnk", attacker_owner="Multi0", attacker_x=40, attacker_y=42, attacker_visible=True, target_id=400, target_type="3tnk", target_owner="Multi2", target_x=44, target_y=42, target_visible=True, weapon="90mm", impact_x=44, impact_y=42, lands_in_ticks=2, tick=1)
    env._bridge.observe.return_value = first_look

    result = OpenRAEnv(base_url="http://localhost:8000")._parse_result(serialize_observation(env.reset()))

    attack = result.observation.attacks[0]
    assert (attack.attacker_owner, attack.attacker_id, attack.attacker_cell_x, attack.attacker_cell_y) == ("Multi0", 300, 40, 42)
    assert (attack.target_owner, attack.target_id, attack.target_cell_x, attack.target_cell_y) == ("Multi2", 400, 44, 42)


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
def test_game_starts_with_the_opening_once_planning_ends(MockBridge, MockProcess):
    # Requirement: the LLM plans while the game is held on the Preparing bots screen; the moment the game starts it deploys its MCV and queues the first power plant.
    env = _attached_env()
    sent = _scripted_execute(env, [
        {"tick": 1, "units": [{"type": "mcv", "actor_id": 120}], "buildings": []},
        {"tick": 2, "units": [], "buildings": []},
        {"tick": 3, "units": [], "buildings": [{"type": "fact"}]},
        {"tick": 4, "units": [], "buildings": [{"type": "fact"}]},
    ])

    env._after_planning()

    assert sent[1] == [(ActionType.DEPLOY, 120, CommandModel(action=ActionType.DEPLOY).item_type)]
    assert sent[-1][0][0] == ActionType.BUILD and sent[-1][0][2] == "powr"
    assert env._pending_placements == {"powr": {"cell_x": 0, "cell_y": 0}}


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_opening_is_skipped_when_there_is_no_mcv(MockBridge, MockProcess):
    # Requirement: with no MCV (e.g. already deployed) the opening sends nothing beyond reading the game state.
    env = _attached_env()
    sent = _scripted_execute(env, [{"tick": 1, "units": [], "buildings": [{"type": "fact"}]}])

    env._after_planning()

    assert sent == [[]]
    assert env._pending_placements == {}


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_briefing_under_fog_gives_the_player_list_but_no_enemy_positions(MockBridge, MockProcess):
    # Requirement: the LLM is only told what any player could discern: who is playing (lobby info), its own start and the map; under fog, nothing about where others are.
    env = _attached_env()
    env.reset()

    briefing = env._briefing()

    assert "Map: Test Map, 64x64 cells" in briefing
    assert "MCV (mcv) at (10,12)" in briefing
    assert "- LLM (test-model) (you): team none, faction england" in briefing
    assert "- Normal AI: enemy, team none, faction Random, AI" in briefing
    assert "You cannot see any other player's units or buildings yet." in briefing
    assert "estimated" not in briefing.lower()


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_briefing_lists_what_it_can_see_of_each_player(MockBridge, MockProcess):
    # Requirement: with no fog, the LLM is told where the other players are, attributed to the player who owns them.
    env = _attached_env(visible_enemy_building=True)
    env.reset()

    briefing = env._briefing()

    assert "- Normal AI: Construction Yard (fact) at (50,52)" in briefing


def _spatial(width, height, impassable_cells):
    channels = 9
    values = [0.0] * (width * height * channels)
    for index in range(width * height):
        values[index * channels + 3] = 0.0 if index < impassable_cells else 1.0
        values[index * channels + 4] = 1.0
    return base64.b64encode(struct.pack(f"{len(values)}f", *values)).decode("ascii"), channels


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_rocks_and_cliffs_are_not_reported_as_water(MockBridge, MockProcess):
    # Requirement: only real water terrain (reported by the engine) makes a map naval; impassable land such as cliffs and rocks does not.
    env = _attached_env()
    spatial, channels = _spatial(10, 10, impassable_cells=60)
    env._last_obs = {"map_info": {"width": 10, "height": 10, "map_name": "Land", "water_cells": 0}, "spatial_map": spatial, "spatial_channels": channels, "units": [], "buildings": []}

    analysis = env._map_analysis()

    assert analysis["has_water"] is False
    assert analysis["map_type"] != "island/naval"


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_real_water_makes_the_map_naval(MockBridge, MockProcess):
    # Requirement: a map whose engine-reported water covers most of it is an island/naval map.
    env = _attached_env()
    spatial, channels = _spatial(10, 10, impassable_cells=60)
    env._last_obs = {"map_info": {"width": 10, "height": 10, "map_name": "Islands", "water_cells": 55}, "spatial_map": spatial, "spatial_channels": channels, "units": [], "buildings": []}

    analysis = env._map_analysis()

    assert analysis["has_water"] is True
    assert analysis["map_type"] == "island/naval"


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_lobby_bots_are_never_offered_surrender(MockBridge, MockProcess):
    # Requirement: an LLM bot in a lobby game plays to the end; it must not be able to surrender.
    from tests.conftest import get_tool_names

    env = AttachedOpenRAEnvironment("abc123")

    assert "surrender" not in get_tool_names(env.mcp_server)
    assert "advance" in get_tool_names(env.mcp_server)


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_briefing_lists_what_it_can_build_without_ships_on_a_dry_map(MockBridge, MockProcess):
    # Requirement: the LLM is told its faction's real buildings and units (English name and id), so it doesn't invent units; no naval options on a map without water.
    env = _attached_env()
    env.reset()

    briefing = env._briefing()

    assert "Power Plant (powr)" in briefing
    assert "Rifle Infantry (e1)" in briefing
    assert "Naval Yard (syrd)" not in briefing
    assert "Destroyer (dd)" not in briefing


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_planning_cannot_restart_once_the_game_has_started(MockBridge, MockProcess):
    # Requirement: after the one planning reply the game runs; the LLM cannot re-enter planning on its first (or any later) turn.
    from tests.conftest import get_tool_fn

    env = _attached_env()
    env.reset()
    env._planning_completed = True

    result = get_tool_fn(env.mcp_server, "start_planning_phase")()

    assert result["planning_complete"] is True
    assert "error" in result
    assert env._planning_active is False


@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
def test_map_analysis_never_guesses_where_the_enemy_is(MockBridge, MockProcess):
    # Requirement: the LLM only learns enemy positions it can see; the analysis drops the opposite-corner guess and notes built on it.
    env = _attached_env()
    spatial, channels = _spatial(10, 10, impassable_cells=10)
    env._last_obs = {"map_info": {"width": 10, "height": 10, "map_name": "Land", "water_cells": 0}, "spatial_map": spatial, "spatial_channels": channels, "units": [], "buildings": []}

    analysis = env._map_analysis()

    assert "enemy_estimated_position" not in analysis
    assert "base_to_enemy_distance" not in analysis
    assert all(quadrant["note"] != "enemy base area" for quadrant in analysis["quadrant_summary"].values())
    assert not any("enemy" in note.lower() for note in analysis["strategic_notes"])
