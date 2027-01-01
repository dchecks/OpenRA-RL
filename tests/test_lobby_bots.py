"""Tests for lobby bots: non-LLM bots decide one action per observation until the game is over."""

import ast
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openra_env.bots import BOTS_DIR, LOBBY_BOTS, lobby_bot_classes, lobby_fluent, lobby_rules_yaml
from openra_env.bots.base import LobbyBot, ObservationBot
from openra_env.bots.infantry_push.infantry_push import ScriptedBot
from openra_env.bots.llm.llm import LLMBot
from openra_env.bots.mcp_bot.mcp_bot import MCPBot
from openra_env.models import OpenRAAction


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

    with patch("openra_env.bots.base.OpenRAEnv", return_value=client):
        await bot.play("http://127.0.0.1:1", "test-session")

    env.reset.assert_awaited_once()
    assert env.step.await_count == 3
    assert bot.decisions == 3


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


def test_websocket_frame_logs_drop_to_trace_level(monkeypatch):
    # Requirement: websocket frame dumps log at TRACE, below the DEBUG level every bot process runs at, so they don't flood bot logs; other records are untouched.
    import logging

    from openra_env.cli.commands import TRACE, TraceLevelFilter

    monkeypatch.setattr(logging.getLogger(), "level", logging.DEBUG)
    frame = logging.LogRecord("websockets.client", logging.DEBUG, __file__, 1, "> TEXT %r", ("{}",), None)
    info = logging.LogRecord("websockets.client", logging.INFO, __file__, 1, "connection open", (), None)

    assert TraceLevelFilter().filter(frame) is False
    assert (frame.levelno, frame.levelname) == (TRACE, "TRACE")
    assert TraceLevelFilter().filter(info) is True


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
