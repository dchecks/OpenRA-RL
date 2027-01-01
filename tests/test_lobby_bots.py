"""Tests for lobby bots: non-LLM bots decide one action per observation until the game is over."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openra_env.bots import LOBBY_BOTS, lobby_bot_classes, lobby_fluent, lobby_rules_yaml
from openra_env.bots.base import LobbyBot, ObservationBot
from openra_env.bots.infantry_push.infantry_push import ScriptedBot
from openra_env.bots.llm.llm import LLMBot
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


def test_generated_fluent_gives_each_bot_its_own_name():
    # Requirement: the lobby slot and in-game player show the bot's own name, not the generic "AI Player".
    with patch.object(LLMBot, "saved_llm", return_value={"model": "test-model"}):
        fluent = lobby_fluent()

    assert "bot-lobby-rl-agent =\n    .name = LLM (test-model)\n" in fluent
    assert "bot-lobby-scripted-agent =\n    .name = Infantry Push\n" in fluent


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


def test_llm_warm_up_loads_the_saved_ollama_model_and_keeps_it_loaded():
    # Requirement: placing the LLM bot in a lobby slot loads its Ollama model so the game doesn't wait for a cold start.
    config = {"provider": "ollama", "llm": {"base_url": "http://localhost:11434/v1/chat/completions", "model": "test-model"}}
    with patch("openra_env.bots.llm.llm.load_saved_config", return_value=config), \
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
    with patch("openra_env.bots.llm.llm.load_saved_config", return_value={"provider": "openrouter", "llm": {}}), \
            patch("openra_env.bots.llm.llm.httpx.post") as post:
        LLMBot.warm_up()

    post.assert_not_called()


def test_lobby_game_starts_with_the_honest_briefing_not_the_guessing_one():
    # Requirement: at game start a lobby LLM gets its strategy and the lobby briefing (visible positions only), not the generic briefing with a guessed enemy position.
    from openra_env.bots.llm.llm import LOBBY_GAME_START

    message = LOBBY_GAME_START.format(strategy_section="\n\n## Strategy\nRush", briefing="Enemy likely near: (102, 37)", planning_briefing="Players in this game: Normal AI", barracks_type="tent", mcv_note="")

    assert "Players in this game: Normal AI" in message
    assert "Enemy likely near" not in message
    assert "Rush" in message


def test_every_lobby_bot_lives_in_its_own_folder():
    # Requirement: a bot is a folder under openra_env/bots/ whose entry file is named after the folder; discovery loads only that file, with no other registration.
    modules = [bot_class.__module__.split(".") for bot_class in LOBBY_BOTS.values()]

    assert LOBBY_BOTS["scripted-agent"].__module__ == "openra_env.bots.infantry_push.infantry_push"
    assert LOBBY_BOTS["rl-agent"].__module__ == "openra_env.bots.llm.llm"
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
