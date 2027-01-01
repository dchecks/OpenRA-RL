"""Tests for the bot debug window: the LLM bot's trace is streamed live to one window."""

import asyncio
import json
import sys
from unittest.mock import patch

from openra_env.bots.llm.agent import _trace_message

from openra_env.bots.llm.telemetry import DebugTelemetry, TelemetryTrace
from openra_env.bots.llm.debug_hub import DebugHub


def test_every_trace_entry_is_published_with_the_bot_identity(tmp_path):
    # Requirement: each message the LLM agent records (reasoning, tool calls, results) reaches the debug window, tagged with its bot.
    with patch("openra_env.bots.llm.telemetry.DEBUG_LOG_DIR", tmp_path):
        telemetry = DebugTelemetry("abc123", "LLM (test-model)")
    trace = TelemetryTrace(telemetry)
    with patch("openra_env.bots.llm.telemetry.httpx.post") as post:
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


def test_thinking_is_kept_in_the_trace_and_written_to_the_debug_log(tmp_path):
    # Requirement: the model's thinking (Ollama's "reasoning" field) is recorded in full in the bot's debug log, not just shown.
    reply = {"role": "assistant", "content": "", "reasoning": "Power first, then barracks.", "tool_calls": [{"function": {"name": "advance", "arguments": "{}"}}]}
    with patch("openra_env.bots.llm.telemetry.DEBUG_LOG_DIR", tmp_path):
        telemetry = DebugTelemetry("abc123", "LLM (test-model)")
    trace = TelemetryTrace(telemetry)
    with patch("openra_env.bots.llm.telemetry.httpx.post"):
        _trace_message(trace, phase="game", turn=4, message=reply)

    assert trace[0]["reasoning"] == "Power first, then barracks."
    logged = [json.loads(line) for line in telemetry.log_path.read_text().splitlines()]
    assert logged[0]["entry"]["reasoning"] == "Power first, then barracks."
    assert telemetry.log_path.name.endswith("-llm-test-model-abc123.jsonl")


def test_the_llm_bot_launches_its_own_debug_window_process():
    # Requirement: the LLM plugin starts the debug window from its own folder (python -m), not through an openra-rl CLI command, and follows the game's process.
    with patch.object(DebugTelemetry, "hub_running", return_value=False), patch("openra_env.bots.llm.telemetry.subprocess.Popen") as popen:
        DebugTelemetry.ensure_hub(4321)

    assert popen.call_args.args[0] == [sys.executable, "-m", "openra_env.bots.llm.debug_window", "--game-pid", "4321"]
