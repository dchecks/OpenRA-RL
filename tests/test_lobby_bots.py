"""Tests for lobby bots: non-LLM bots decide one action per observation until the game is over."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openra_env.bots import LOBBY_BOTS, lobby_bot_classes, lobby_fluent, lobby_rules_yaml
from openra_env.bots.base import LobbyBot, ObservationBot
from openra_env.bots.llm import LLMBot
from openra_env.bots.scripted import ScriptedBot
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
    assert LOBBY_BOTS == {"rl-agent": LLMBot, "scripted-agent": ScriptedBot}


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
        await bot.play("http://127.0.0.1:1")

    env.reset.assert_awaited_once()
    assert env.step.await_count == 3
    assert bot.decisions == 3
