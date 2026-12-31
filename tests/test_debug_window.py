"""Tests for the bot debug window: the LLM bot's trace is streamed live to one window."""

import asyncio
from unittest.mock import patch

from openra_env.bots.telemetry import DebugTelemetry, TelemetryTrace
from openra_env.local.debug_hub import DebugHub


def test_every_trace_entry_is_published_with_the_bot_identity():
    # Requirement: each message the LLM agent records (reasoning, tool calls, results) reaches the debug window, tagged with its bot.
    telemetry = DebugTelemetry("abc123", "LLM (test-model)")
    trace = TelemetryTrace(telemetry)
    with patch("openra_env.bots.telemetry.httpx.post") as post:
        trace.append({"role": "assistant", "phase": "game", "turn": 3, "content": "Build power"})

    assert trace == [{"role": "assistant", "phase": "game", "turn": 3, "content": "Build power"}]
    event = post.call_args.kwargs["json"]
    assert event["session"] == "abc123"
    assert event["bot"] == "LLM (test-model)"
    assert event["entry"]["content"] == "Build power"
    assert event["time"].endswith("+00:00")


def test_window_receives_earlier_events_then_live_ones():
    # Requirement: opening the window shows what already happened, then streams new events as they arrive.
    hub = DebugHub(game_pid=1)
    hub.add({"session": "abc123", "entry": {"role": "status", "content": "first"}})

    async def read_two():
        stream = hub.stream()
        first = await stream.__anext__()
        hub.add({"session": "abc123", "entry": {"role": "status", "content": "second"}})
        second = await stream.__anext__()
        await stream.aclose()
        return first, second

    first, second = asyncio.run(read_two())
    assert '"first"' in first and first.startswith("data: ")
    assert '"second"' in second
    assert hub.subscribers == []


def test_window_stays_open_after_the_game_when_close_with_game_is_unticked():
    # Requirement: the "Close when OpenRA-RL closes" tick box decides whether the window closes once the game process is gone.
    hub = DebugHub(game_pid=999999999)

    assert hub.should_close() is True
    hub.close_with_game = False
    assert hub.should_close() is False
