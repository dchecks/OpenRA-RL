"""Tests for lobby bots: non-LLM bots decide one action per observation until the game is over."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openra_env.bots import LOBBY_BOTS
from openra_env.bots.base import ObservationBot
from openra_env.bots.llm import LLMBot
from openra_env.bots.scripted import ScriptedBot
from openra_env.models import OpenRAAction


class CountingBot(ObservationBot):

    def __init__(self):
        self.decisions = 0

    def decide(self, obs):
        self.decisions += 1
        return OpenRAAction(commands=[])


def _result(done):
    return MagicMock(done=done, observation=MagicMock(tick=0, result="win" if done else ""))


def test_lobby_bot_types_match_the_engine_bot_types():
    # Requirement: each lobby dropdown entry (rl-bot.yaml Type) maps to a Python bot.
    assert LOBBY_BOTS == {"rl-agent": LLMBot, "scripted-agent": ScriptedBot}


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
