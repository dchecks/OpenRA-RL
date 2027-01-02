"""Tests for lobby bots: non-LLM bots decide one action per observation until the game is over."""

import ast
import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openra_env import dev
from openra_env.bots import BOTS_DIR, LOBBY_BOTS, lobby_bot_classes, lobby_fluent, lobby_rules_yaml
from openra_env.bots.base import DEBUG_STATE_STEPS, LobbyBot, ObservationBot
from openra_env.bots.infantry_push.infantry_push import ScriptedBot
from openra_env.bots.llm.llm import LLMBot
from openra_env.bots.mcp_bot.mcp_bot import MCPBot
from openra_env.generated import rl_bridge_pb2
from openra_env.cli.commands import cmd_attach, serve_and_play
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, EconomyInfo, MapInfoModel, OpenRAAction, OpenRAObservation, UnitInfoModel
from openra_env.server.attached_environment import AttachedOpenRAEnvironment
from tests.conftest import get_tool_fn, get_tool_names


class CountingBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Counting"

    def __init__(self):
        self.decisions = 0

    def decide(self, obs):
        self.decisions += 1
        return OpenRAAction(commands=[])


def _result(done):
    return MagicMock(done=done, observation=MagicMock(tick=0, result="win" if done else ""))


class TrainingBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Training"

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        if obs.tick == 3:
            return OpenRAAction(commands=[CommandModel(action=ActionType.TRAIN, item_type="e1")])
        return OpenRAAction(commands=[CommandModel(action=ActionType.NO_OP)])


def _observed(tick: int, result: str = "") -> MagicMock:
    obs = OpenRAObservation(tick=tick, result=result, economy=EconomyInfo(cash=500), units=[UnitInfoModel(actor_id=1, type="e1")],
                            buildings=[BuildingInfoModel(actor_id=2, type="fact")], map_info=MapInfoModel(map_name="Mass Confliction"))
    return MagicMock(done=bool(result), observation=obs)


def test_bots_register_themselves_by_their_lobby_type():
    # Requirement: a bot is registered in one place, its own class; the registry is built from LobbyBot subclasses.
    assert LOBBY_BOTS["rl-agent"] is LLMBot
    assert LOBBY_BOTS["scripted-agent"] is ScriptedBot
    assert LOBBY_BOTS["mcp-bot"] is MCPBot


def test_abstract_bases_without_a_lobby_type_are_found_but_not_registered():
    # Requirement: only classes that declare a lobby_type become lobby entries.
    assert ObservationBot in lobby_bot_classes(LobbyBot)
    assert ObservationBot not in LOBBY_BOTS.values()


def test_generated_lobby_rules_list_every_registered_bot_by_its_name_key_and_category():
    # Requirement: the game's skirmish AI list is generated from the registry, one entry per bot, named through a fluent key
    # and listed under its category heading (LLM bots under LLM, non-LLM bots under Custom).
    rules = lobby_rules_yaml()

    assert rules.startswith("Player:\n")
    assert "\tExternalBotBridge@rl-agent:\n\t\tName: bot-lobby-rl-agent.name\n\t\tType: rl-agent\n\t\tCategory: LLM\n" in rules
    assert "\tExternalBotBridge@scripted-agent:\n\t\tName: bot-lobby-scripted-agent.name\n\t\tType: scripted-agent\n\t\tCategory: Custom\n" in rules
    assert "\tExternalBotBridge@mcp-bot:\n\t\tName: bot-lobby-mcp-bot.name\n\t\tType: mcp-bot\n\t\tCategory: Custom\n" in rules


def test_generated_fluent_gives_each_bot_its_own_name():
    # Requirement: the lobby slot and in-game player show the bot's own name, not the generic "AI Player".
    with patch.object(LLMBot, "saved_llm", return_value={"model": "test-model"}):
        fluent = lobby_fluent()

    assert "bot-lobby-rl-agent =\n    .name = LLM (test-model)\n" in fluent
    assert "bot-lobby-scripted-agent =\n    .name = Infantry Push\n" in fluent
    assert "bot-lobby-mcp-bot =\n    .name = MCP Tool Bot\n" in fluent


@pytest.mark.asyncio
async def test_observation_bot_steps_with_its_decisions_until_done():
    # Requirement: the bot resets once, then sends one decided action per step until the game reports done.
    env = MagicMock()
    env.reset = AsyncMock(return_value=_result(False))
    env.step = AsyncMock(side_effect=[_result(False), _result(False), _result(True)])
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=env)
    client.__aexit__ = AsyncMock(return_value=False)
    bot = CountingBot()

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client), patch("openra_env.bots.base.DebugTelemetry"):
        await bot.play("http://127.0.0.1:1", "test-session")

    env.reset.assert_awaited_once()
    assert env.step.await_count == 3
    assert bot.decisions == 3


@pytest.mark.asyncio
async def test_observation_bot_shows_its_start_state_and_result_in_the_debug_window():
    # Requirement: every observation bot opens (or joins) the debug window following the game's pid, posts a status when the game starts,
    # a state line every DEBUG_STATE_STEPS steps (tick, economy, unit and building counts, the commands decided since the last line, no-ops left out)
    # and the result when the game is over.
    env = MagicMock()
    env.reset = AsyncMock(return_value=_observed(0))
    env.step = AsyncMock(side_effect=[_observed(tick) for tick in range(1, DEBUG_STATE_STEPS + 1)] + [_observed(DEBUG_STATE_STEPS + 1, result="win")])
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=env)
    client.__aexit__ = AsyncMock(return_value=False)
    bot = TrainingBot()
    bot.game_pid = 4321

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client), patch("openra_env.bots.base.DebugTelemetry") as telemetry_class:
        await bot.play("http://127.0.0.1:1", "test-session")

    telemetry_class.ensure_hub.assert_called_once_with(4321)
    telemetry_class.assert_called_once_with("test-session", "Training")
    telemetry = telemetry_class.return_value
    statuses = [call.args[0] for call in telemetry.status.call_args_list]
    assert statuses[0].startswith("TrainingBot playing map='Mass Confliction'")
    assert statuses[-1] == f"Game over result='win' steps={DEBUG_STATE_STEPS + 1} tick={DEBUG_STATE_STEPS + 1}"
    entries = [call.args[0] for call in telemetry.publish.call_args_list]
    assert [(entry["role"], entry["phase"], entry["turn"]) for entry in entries] == [("tool", "gameplay", DEBUG_STATE_STEPS)]
    state = json.loads(entries[0]["content"])
    assert (state["tick"], state["economy"]["cash"], state["own_units"], state["own_buildings"]) == (DEBUG_STATE_STEPS, 500, 1, 1)
    assert state["commands"] == [{"action": "train", "item_type": "e1"}]


class GamePidBot(LobbyBot):
    played_with_game_pid = None

    @classmethod
    def lobby_name(cls) -> str:
        return "Game pid"

    async def play(self, server_url: str, session_id: str):
        GamePidBot.played_with_game_pid = self.game_pid


def test_serve_and_play_tells_the_bot_which_process_is_the_game():
    # Requirement: the host hands the bot the game's pid without changing play(server_url, session_id), so its debug window closes with that game.
    with patch.dict("openra_env.bots.LOBBY_BOTS", {"game-pid-bot": GamePidBot}), patch("openenv.core.env_server.create_app"), \
            patch("openra_env.local.background_app.start_background_app"):
        serve_and_play("game-pid-bot", "test-session", 4321)

    assert GamePidBot.played_with_game_pid == 4321


def test_lobby_attach_follows_the_game_that_spawned_it():
    # Requirement: in a lobby game the engine spawns the attach process, so the game to follow is the attach process's parent.
    with patch("openra_env.cli.commands.configure_bot_logging"), patch("threading.Thread"), patch("openra_env.cli.commands.serve_and_play") as serve:
        cmd_attach("scripted-agent", "abc123")

    serve.assert_called_once_with("scripted-agent", "abc123", os.getppid())


def test_dev_run_follows_the_game_it_started():
    # Requirement: the dev run starts the game itself (its parent is the IDE), so the bot follows the pid of the game it started.
    with patch.object(sys, "argv", ["dev", "scripted-agent"]), patch("openra_env.dev.configure_bot_logging"), patch("openra_env.dev.cmd_sync_bots"), \
            patch("openra_env.dev.start_game", return_value=MagicMock(pid=4321)), patch("openra_env.dev.watch_game"), patch("openra_env.dev.serve_and_play") as serve:
        dev.main()

    serve.assert_called_once_with("scripted-agent", "", 4321)


@pytest.mark.asyncio
async def test_mcp_bot_plays_through_the_attach_servers_tools_until_the_game_is_over():
    # Requirement: the MCP tool bot connects to the attach server, plans through the planning tools, then runs its state machine until the game reports done.
    responses = {
        "start_planning_phase": {"planning_active": True, "opponent_summary": "Normal AI"},
        "get_opponent_intel": {"aggressiveness": "high"},
        "end_planning_phase": {"planning_complete": True},
        "get_game_state": {"done": True, "result": "win", "tick": 900},
    }
    env = MagicMock()
    env.reset = AsyncMock(return_value={})
    env.list_tools = AsyncMock(return_value=[])
    env.call_tool = AsyncMock(side_effect=lambda name, **kwargs: responses.get(name, {}))
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=env)
    client.__aexit__ = AsyncMock(return_value=False)
    bot = MCPBot()

    with patch("openra_env.bots.mcp_bot.mcp_bot.OpenRAMCPClient", return_value=client):
        await bot.play("http://127.0.0.1:1", "test-session")

    called = [call.args[0] for call in env.call_tool.await_args_list]
    env.reset.assert_awaited_once()
    assert called[:5] == ["start_planning_phase", "get_faction_briefing", "get_map_analysis", "get_opponent_intel", "end_planning_phase"]
    assert called.count("advance") == 0
    assert env.call_tool.await_args_list[4].kwargs["strategy"].startswith("Defensive opening")
    assert called[-2:] == ["get_game_state", "get_replay_path"]


GAME_OVER_TICK = 400


def _lobby_observation(tick: int) -> rl_bridge_pb2.GameObservation:
    obs = rl_bridge_pb2.GameObservation(tick=tick, done=tick >= GAME_OVER_TICK, result="win" if tick >= GAME_OVER_TICK else "")
    obs.map_info.width = 64
    obs.map_info.height = 64
    obs.map_info.map_name = "Test Map"
    obs.economy.cash = 5000
    obs.economy.power_provided = 100
    obs.economy.power_drained = 50
    obs.players.add(name="MCP Tool Bot", internal_name="Multi1", faction="russia", relationship="self", is_bot=True)
    obs.players.add(name="Normal AI", internal_name="Multi0", faction="england", relationship="enemy", is_bot=True)
    if tick < 3:
        obs.units.add(actor_id=120, type="mcv", cell_x=10, cell_y=12, is_idle=True, owner="Multi1")
        return obs
    obs.buildings.add(actor_id=200, type="fact", cell_x=10, cell_y=12, hp_percent=1.0, owner="Multi1")
    obs.buildings.add(actor_id=201, type="powr", cell_x=13, cell_y=12, hp_percent=0.1, owner="Multi1")
    obs.buildings.add(actor_id=202, type="barr", cell_x=7, cell_y=12, hp_percent=1.0, owner="Multi1")
    obs.buildings.add(actor_id=203, type="proc", cell_x=10, cell_y=15, hp_percent=1.0, owner="Multi1")
    obs.buildings.add(actor_id=204, type="weap", cell_x=10, cell_y=9, hp_percent=1.0, owner="Multi1")
    obs.available_production.extend(["powr", "barr", "proc", "weap", "e1", "apc", "1tnk"])
    for index in range(8):
        obs.units.add(actor_id=300 + index, type="e1", cell_x=12, cell_y=14, is_idle=True, can_attack=True, owner="Multi1")
    obs.visible_enemy_buildings.add(actor_id=900, type="fact", cell_x=50, cell_y=52, owner="Multi0")
    return obs


class LobbyToolClient:

    def __init__(self, env: AttachedOpenRAEnvironment):
        self.env = env
        self.called: list[str] = []

    async def __aenter__(self) -> "LobbyToolClient":
        return self

    async def __aexit__(self, *args: object):
        return False

    async def reset(self) -> dict:
        return self.env.reset().model_dump()

    async def list_tools(self) -> list[str]:
        return sorted(get_tool_names(self.env.mcp_server))

    async def call_tool(self, name: str, **kwargs: object) -> object:
        self.called.append(name)
        tool = get_tool_fn(self.env.mcp_server, name)
        if tool is None:
            raise RuntimeError(f"Tool '{name}' failed: Unknown tool: {name}")
        return await asyncio.to_thread(tool, **kwargs)


@pytest.mark.asyncio
@patch("openra_env.server.openra_environment.OpenRAProcessManager")
@patch("openra_env.server.openra_environment.BridgeClient")
async def test_mcp_bot_plays_a_lobby_game_with_only_the_lobby_servers_tools(MockBridge, MockProcess, tmp_path):
    # Requirement: in a lobby game the attach server leaves out the redundant read tools (get_units, get_buildings, get_production, get_economy,
    # get_enemies); the MCP tool bot reads what it needs from get_game_state and plays its build, train, attack and sustain phases to the end.
    env = AttachedOpenRAEnvironment("test-session")
    ticks = iter(range(10_000))
    env._bridge = MagicMock()
    env._bridge.wait_for_ready = MagicMock(return_value=True)
    env._bridge.get_state = MagicMock(return_value=MagicMock(tick=0, player_faction="russia", enemy_faction="england"))
    env._bridge.observe = MagicMock(side_effect=lambda: _lobby_observation(0))
    env._bridge.fast_advance_unary = MagicMock(side_effect=lambda *args, **kwargs: _lobby_observation(next(ticks)))
    env._get_replay_dir = lambda: tmp_path
    client = LobbyToolClient(env)

    with patch("openra_env.bots.mcp_bot.mcp_bot.OpenRAMCPClient", return_value=client):
        await MCPBot().play("http://127.0.0.1:1", "test-session")

    assert {"get_units", "get_buildings", "get_production", "get_economy", "get_enemies"}.isdisjoint(get_tool_names(env.mcp_server))
    assert {"build_structure", "build_unit", "set_stance", "guard_target", "attack_move", "repair_building", "sell_building", "move_units"} <= set(client.called)
    assert client.called[-2:] == ["get_game_state", "get_replay_path"]


def test_llm_warm_up_loads_the_saved_ollama_model_and_keeps_it_loaded():
    # Requirement: placing the LLM bot in a lobby slot loads its Ollama model so the game doesn't wait for a cold start.
    config = {"provider": "ollama", "llm": {"base_url": "http://localhost:11434/v1/chat/completions", "model": "test-model"}}
    with patch.object(LLMBot, "saved_config", return_value=config), \
            patch("openra_env.bots.llm.llm.httpx.get", return_value=MagicMock(status_code=200)), \
            patch("openra_env.bots.llm.llm.httpx.post", return_value=MagicMock(status_code=200)) as post, \
            patch("openra_env.bots.llm.llm.subprocess.run") as run:
        LLMBot.warm_up()

    post.assert_called_once()
    assert post.call_args.args[0] == "http://localhost:11434/api/generate"
    assert post.call_args.kwargs["json"] == {"model": "test-model", "keep_alive": "1h"}
    run.assert_not_called()


def test_llm_warm_up_does_nothing_for_hosted_providers():
    # Requirement: only a local Ollama model needs loading; hosted providers are left alone.
    with patch.object(LLMBot, "saved_config", return_value={"provider": "openrouter", "llm": {}}), \
            patch("openra_env.bots.llm.llm.httpx.post") as post:
        LLMBot.warm_up()

    post.assert_not_called()


def test_lobby_game_starts_with_the_honest_briefing_not_the_guessing_one():
    # Requirement: at game start a lobby LLM gets its strategy and the lobby briefing (visible positions only), not the generic briefing with a guessed enemy position.
    from openra_env.bots.llm.agent import LOBBY_GAME_START

    message = LOBBY_GAME_START.format(strategy_section="\n\n## Strategy\nRush", planning_briefing="Players in this game: Normal AI", mcv_note="")

    assert "Players in this game: Normal AI" in message
    assert "{briefing}" not in LOBBY_GAME_START
    assert "Rush" in message


@pytest.mark.asyncio
async def test_llm_bot_plays_its_own_game_loop_with_the_saved_model():
    # Requirement: the LLM bot runs the game loop from its own plugin folder, against the attach server, with the model saved in ~/.openra-rl/config.yaml.
    saved = {"provider": "ollama", "llm": {"base_url": "http://localhost:11434/v1/chat/completions", "model": "test-model"}}
    with patch.object(LLMBot, "saved_config", return_value=saved), \
            patch("openra_env.bots.llm.llm.DebugTelemetry") as telemetry, \
            patch("openra_env.bots.llm.llm.run_agent", new_callable=AsyncMock) as run_agent:
        await LLMBot().play("http://127.0.0.1:1", "test-session")

    server_url, llm_config, trace = run_agent.await_args.args
    assert server_url == "http://127.0.0.1:1"
    assert (llm_config.model, llm_config.base_url) == ("test-model", "http://localhost:11434/v1/chat/completions")
    assert trace.telemetry is telemetry.return_value


def test_every_lobby_bot_lives_in_its_own_folder():
    # Requirement: a bot is a folder under openra_env/bots/ whose entry file is named after the folder; discovery loads only that file, with no other registration.
    modules = [bot_class.__module__.split(".") for bot_class in LOBBY_BOTS.values()]

    assert LOBBY_BOTS["scripted-agent"].__module__ == "openra_env.bots.infantry_push.infantry_push"
    assert LOBBY_BOTS["rl-agent"].__module__ == "openra_env.bots.llm.llm"
    assert LOBBY_BOTS["mcp-bot"].__module__ == "openra_env.bots.mcp_bot.mcp_bot"
    assert all(len(parts) == 4 and parts[2] == parts[3] for parts in modules)
    assert "openra_env.bots.llm.telemetry" not in {bot_class.__module__ for bot_class in LOBBY_BOTS.values()}


def test_websocket_and_http_client_logs_drop_to_trace_level(monkeypatch):
    # Requirement: websockets, httpx and httpcore chatter below WARNING logs at TRACE, below the DEBUG level every bot process runs at; their warnings and everyone else's records are untouched.
    import logging

    from openra_env.cli.commands import TRACE, TraceLevelFilter

    monkeypatch.setattr(logging.getLogger(), "level", logging.DEBUG)
    frame, request, connection, warning, own = (logging.LogRecord(name, level, __file__, 1, "message", (), None) for name, level in (
        ("websockets.client", logging.DEBUG), ("httpx", logging.INFO), ("httpcore.http11", logging.DEBUG), ("httpx", logging.WARNING), ("openra_env", logging.DEBUG)))

    assert [TraceLevelFilter().filter(item) for item in (frame, request, connection)] == [False, False, False]
    assert (request.levelno, request.levelname) == (TRACE, "TRACE")
    assert TraceLevelFilter().filter(warning) is True and warning.levelname == "WARNING"
    assert TraceLevelFilter().filter(own) is True and own.levelname == "DEBUG"


PACKAGE_DIR = BOTS_DIR.parent
PLUGIN_DIRS = sorted(path for path in BOTS_DIR.iterdir() if path.is_dir() and not path.name.startswith(("_", ".")))
PLUGIN_MAY_IMPORT = ("openra_env.bots.base", "openra_env.models")


def package_imports(path: Path) -> set[str]:
    package = ".".join(path.relative_to(PACKAGE_DIR.parent).parts[:-1])
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = ".".join(package.split(".")[:len(package.split(".")) - node.level + 1]) if node.level else ""
            module = ".".join(part for part in (parent, node.module) if part)
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return {name for name in names if name == "openra_env" or name.startswith("openra_env.")}


def within(name: str, root: str) -> bool:
    return name == root or name.startswith(f"{root}.")


def test_plugins_import_only_the_bot_base_and_models_from_the_package():
    # Requirement: every folder under openra_env/bots/ is a self-contained plugin: from the rest of openra_env it may import only openra_env.bots.base
    # and openra_env.models (plus its own files, third-party libraries and the standard library).
    violations = []
    for plugin_dir in PLUGIN_DIRS:
        roots = (*PLUGIN_MAY_IMPORT, f"openra_env.bots.{plugin_dir.name}")
        for path in sorted(plugin_dir.rglob("*.py")):
            violations += [f"{path.relative_to(PACKAGE_DIR)}: {name}" for name in sorted(package_imports(path)) if not any(within(name, root) or within(root, name) for root in roots)]

    assert {"infantry_push", "dan_bot", "llm", "mcp_bot"} <= {plugin_dir.name for plugin_dir in PLUGIN_DIRS}
    assert "openra_env.bots.base" in package_imports(BOTS_DIR / "llm" / "llm.py")
    assert violations == []


def test_nothing_outside_a_plugin_imports_from_it():
    # Requirement: nothing in openra_env outside a plugin's own folder imports from that plugin; the host reaches bots only through discovery and LobbyBot.
    violations = []
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        for plugin_dir in PLUGIN_DIRS:
            if plugin_dir not in path.parents:
                violations += [f"{path.relative_to(PACKAGE_DIR)}: {name}" for name in sorted(package_imports(path)) if within(name, f"openra_env.bots.{plugin_dir.name}")]

    assert violations == []


HOT_BOT_SOURCE = '''from openra_env.bots.base import ObservationBot
from openra_env.models import ActionType, CommandModel, OpenRAAction


class HotBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Hot"

    def decide(self, obs) -> OpenRAAction:
        return OpenRAAction(commands=[CommandModel(action=ActionType.{action})])
'''


def test_bot_code_saved_mid_game_replaces_the_running_code_and_keeps_its_state(tmp_path, monkeypatch):
    # Requirement: saving a change in a bot's folder while it plays swaps the running bot onto the new code, keeping its
    # attributes; code that fails to load leaves the previous code playing.
    import importlib

    from openra_env.bots import base

    folder = tmp_path / "hotbot"
    folder.mkdir()
    entry = folder / "hotbot.py"
    entry.write_text(HOT_BOT_SOURCE.format(action="NO_OP"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(base, "RELOAD_CHECK_SECONDS", 0)
    try:
        bot = importlib.import_module("hotbot.hotbot").HotBot()
        bot.memory = "kept"
        reloader = base.BotReloader(bot)

        entry.write_text(HOT_BOT_SOURCE.format(action="DEPLOY"))
        os.utime(entry, (entry.stat().st_atime, entry.stat().st_mtime + 10))
        assert reloader.reload(bot) is True
        assert bot.decide(None).commands[0].action == ActionType.DEPLOY
        assert bot.memory == "kept"

        entry.write_text("def broken(:\n")
        os.utime(entry, (entry.stat().st_atime, entry.stat().st_mtime + 20))
        assert reloader.reload(bot) is False
        assert bot.decide(None).commands[0].action == ActionType.DEPLOY
    finally:
        for name in [name for name in sys.modules if name == "hotbot" or name.startswith("hotbot.")]:
            del sys.modules[name]


HOT_HELPER_BOT_SOURCE = '''from openra_env.bots.base import ObservationBot
from openra_env.models import ActionType, CommandModel, OpenRAAction

from hotbot.alpha import Helper


class HotBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Hot"

    def __init__(self):
        self.helpers = [Helper()]

    def decide(self, obs) -> OpenRAAction:
        return OpenRAAction(commands=[CommandModel(action=self.helpers[0].action())])
'''


def test_a_reload_follows_imports_between_files_and_moves_held_objects_onto_the_new_code(tmp_path, monkeypatch):
    # Requirement: a save that makes one file import a new name from a file later in the alphabet still reloads, and objects the bot already
    # holds (its goals, intel, items) run the new code afterwards, not just the bot class.
    import importlib

    from openra_env.bots import base

    folder = tmp_path / "hotbot"
    folder.mkdir()
    (folder / "hotbot.py").write_text(HOT_HELPER_BOT_SOURCE)
    alpha, zeta = folder / "alpha.py", folder / "zeta.py"
    alpha.write_text("from openra_env.models import ActionType\n\n\nclass Helper:\n    def action(self):\n        return ActionType.NO_OP\n")
    zeta.write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(base, "RELOAD_CHECK_SECONDS", 0)
    try:
        bot = importlib.import_module("hotbot.hotbot").HotBot()
        importlib.import_module("hotbot.zeta")
        reloader = base.BotReloader(bot)

        zeta.write_text("from openra_env.models import ActionType\n\nCHOSEN = ActionType.DEPLOY\n")
        alpha.write_text("from hotbot.zeta import CHOSEN\n\n\nclass Helper:\n    def action(self):\n        return CHOSEN\n")
        for changed in (alpha, zeta):
            os.utime(changed, (changed.stat().st_atime, changed.stat().st_mtime + 10))
        assert reloader.reload(bot) is True
        assert bot.decide(None).commands[0].action == ActionType.DEPLOY
    finally:
        for name in [name for name in sys.modules if name == "hotbot" or name.startswith("hotbot.")]:
            del sys.modules[name]


class FailingOnceBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Failing once"

    def __init__(self):
        self.calls = 0

    def decide(self, obs):
        self.calls += 1
        if self.calls == 1:
            raise ValueError("half-written code")
        return OpenRAAction(commands=[CommandModel(action=ActionType.DEPLOY, actor_id=1)])


@pytest.mark.asyncio
async def test_an_error_in_decide_plays_a_no_op_instead_of_ending_the_game():
    # Requirement: while the bot is being edited live, an exception in decide() is logged and that step plays no commands;
    # the game carries on so the next save can fix it.
    env = MagicMock()
    env.reset = AsyncMock(return_value=_result(False))
    env.step = AsyncMock(side_effect=[_result(False), _result(True)])
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=env)
    client.__aexit__ = AsyncMock(return_value=False)
    bot = FailingOnceBot()

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client), patch("openra_env.bots.base.DebugTelemetry"):
        await bot.play("http://127.0.0.1:1", "test-session")

    sent = [call.args[0].commands for call in env.step.await_args_list]
    assert sent[0] == []
    assert sent[1][0].action == ActionType.DEPLOY


class PreparingBot(ObservationBot):

    @classmethod
    def lobby_name(cls) -> str:
        return "Preparing"

    def __init__(self, events: list[str], failure: Exception | None = None):
        self.events = events
        self.failure = failure

    async def prepare(self, obs):
        self.events.append(f"prepare tick={obs.tick}")
        if self.failure:
            raise self.failure

    def decide(self, obs):
        self.events.append(f"decide tick={obs.tick}")
        return OpenRAAction(commands=[])


def _held_game(events: list[str]) -> tuple[MagicMock, MagicMock]:
    async def step(action):
        events.append("step")
        return _observed(1, result="win")

    env = MagicMock()
    env.reset = AsyncMock(return_value=_observed(0))
    env.step = AsyncMock(side_effect=step)
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=env)
    client.__aexit__ = AsyncMock(return_value=False)
    return env, client


@pytest.mark.asyncio
async def test_observation_bot_prepares_on_the_first_observation_before_play_starts():
    # Requirement: the game is held on the Preparing bots screen until the bot's first step; prepare() runs once with the first observation
    # before any decision or step, so a bot can plan before play starts.
    events = []
    env, client = _held_game(events)

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client), patch("openra_env.bots.base.DebugTelemetry"):
        await PreparingBot(events).play("http://127.0.0.1:1", "test-session")

    assert events == ["prepare tick=0", "decide tick=0", "step"]


@pytest.mark.asyncio
async def test_a_failed_prepare_shows_in_the_debug_window_and_leaves_the_game_unplayed():
    # Requirement: an exception in prepare() is shown in the debug window and ends the bot before it sends a single step.
    events = []
    env, client = _held_game(events)

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client), patch("openra_env.bots.base.DebugTelemetry") as telemetry_class:
        with pytest.raises(ValueError, match="no plan"):
            await PreparingBot(events, ValueError("no plan")).play("http://127.0.0.1:1", "test-session")

    assert events == ["prepare tick=0"]
    assert telemetry_class.return_value.status.call_args_list[-1].args[0] == "prepare() failed: ValueError('no plan')"
