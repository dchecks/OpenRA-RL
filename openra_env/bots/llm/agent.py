"""LLM agent that plays Red Alert using any OpenAI-compatible model.

Supports OpenRouter, Ollama, LM Studio, or any local/remote endpoint
that implements the OpenAI Chat Completions API with tool calling.
"""

import asyncio
import difflib
import json
import re
import time

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from openra_env.bots.llm.mcp_ws_client import OpenRAMCPClient
from openra_env.bots.llm.memory import EventTracker, GameMemory, build_reflection_prompt, parse_reflection_response
from openra_env.bots.llm.naming import args_from_llm, describe, for_llm

SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text(encoding="utf-8").strip()
LOBBY_PLANNING_PROMPT = """The match has not started yet. Every player is waiting on the loading screen until you reply, so answer in one reply.

{briefing}

Decide your strategy for this match from who you are, the map and the players above. Reply with a single call to end_planning_phase(strategy=...) giving your build order, economy plan,
army composition, and when and where you will attack. Do not call any other tool: the game starts as soon as you reply."""
LOBBY_GAME_START = "Game started!{strategy_section}\n\n## Your briefing\n{planning_briefing}{mcv_note}"
PLANNING_NUDGE = "Call end_planning_phase(strategy='...') when ready to start."
NO_TOOL_NUDGE = "No tool was called. A tool call is required each turn."
COMPRESSION_SUFFIX = "Game continues from current state."
SANITIZE_BRIDGE = "Acknowledged. Continuing."
REFLECTION_SYSTEM_PROMPT = "You are an RTS game analyst. Provide concise match analysis."
PLANNING_PHASE_TOOLS = {"start_planning_phase", "end_planning_phase", "get_planning_status"}
BUILD_KEYWORDS = {"build", "place", "train", "produce", "construct"}
BUILD_TOOLS = ("build_unit", "build_structure", "build_and_place")
MAX_TIME_S = 1800
MAX_CONSECUTIVE_ERRORS = 3
CHECKPOINT_INTERVAL = 3000
MEMORY_DIR = Path.home() / ".openra-rl" / "memory"
MEMORY_MAX_ENTRIES = 5
ENEMY_PLAYER = re.compile(r"^- (.+): enemy, team ", re.MULTILINE)


class LLMConfig(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    api_key: str = ""
    model: str = "qwen/qwen3-coder-next"
    max_tokens: int = 1500
    temperature: float | None = None
    top_p: float | None = None
    keep_last_messages: int = 40
    compression_strategy: str = "sliding_window"
    compression_trigger: int = 0
    max_retries: int = 4
    retry_backoff_s: int = 10
    request_timeout_s: float = 120.0
    reasoning_effort: str | None = None
    extra_headers: dict[str, str] = Field(default_factory=lambda: {"HTTP-Referer": "https://github.com/openra-rl", "X-Title": "OpenRA-RL Agent"})


def _looks_like_tool_capability_error(error_text: str) -> bool:
    """Best-effort detection of provider errors indicating no tool support."""
    text = error_text.lower()
    # Only match phrases that unambiguously refer to tool-calling capability.
    # "no endpoints found" is too generic on its own — guard it with "tool".
    if "no endpoints found" in text and "tool" in text:
        return True
    markers = (
        "support tool use",
        "does not support tool",
        "tool calling",
        "tools are not supported",
    )
    return any(m in text for m in markers)


def _format_llm_api_error(status_code: int, error_text: str, llm_config: LLMConfig) -> str:
    """Map raw provider errors to clear, actionable runtime messages."""
    error_lower = error_text.lower()

    if status_code in (401, 403):
        return (
            f"Authentication failed ({status_code}). "
            "Check your API key: openra-rl config"
        )

    if status_code == 400 and "model" in error_lower:
        return (
            f"Invalid model ID '{llm_config.model}'. "
            "Update with: openra-rl config"
        )

    if status_code == 429:
        return "Rate limited by LLM provider. Wait a minute and retry."

    if status_code == 404 and _looks_like_tool_capability_error(error_text):
        is_openrouter = "openrouter.ai" in llm_config.base_url.lower()
        if is_openrouter:
            return (
                f"Model '{llm_config.model}' has no OpenRouter route that supports tool calling. "
                "OpenRA-RL requires tool-calling models. "
                "Use a tool-capable model/route (often not ':free'), or use Ollama "
                "with qwen3:32b or qwen3:4b."
            )
        return (
            f"Model '{llm_config.model}' does not support tool calling on this endpoint. "
            "OpenRA-RL requires tool-calling models."
        )

    return f"LLM API error {status_code}: {error_text}"


async def _preflight_tool_calling_support(llm_config: LLMConfig) -> tuple[bool, str]:
    """Check OpenRouter model route support for tool calling before game start.

    Returns:
        (True, "") when preflight passes or does not apply.
        (False, reason) when preflight confirms tools are unsupported.
    """
    if "openrouter.ai" not in llm_config.base_url.lower():
        return True, ""

    preflight_cfg = llm_config.model_copy(
        update={
            "max_tokens": 1,
            "request_timeout_s": min(llm_config.request_timeout_s, 30.0),
        }
    )
    preflight_messages = [
        {"role": "user", "content": "Tool-calling preflight check. Reply briefly."},
    ]
    preflight_tools = [
        {
            "type": "function",
            "function": {
                "name": "preflight_ping",
                "description": "Preflight-only tool for capability check.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    try:
        await chat_completion(preflight_messages, preflight_tools, preflight_cfg)
        return True, ""
    except RuntimeError as e:
        msg = str(e)
        if _looks_like_tool_capability_error(msg):
            return False, msg
        raise


def briefing_opponents(briefing: str) -> str:
    return ", ".join(ENEMY_PLAYER.findall(briefing)) or "unknown"


def format_state_briefing(state: dict) -> str:
    """Format game state (from get_game_state tool) into a compact turn briefing with positions."""
    if not isinstance(state, dict) or "tick" not in state:
        return ""

    eco = state.get("economy", {})
    tick = state["tick"]
    cash = eco.get("cash", 0)
    ore = eco.get("ore", 0)
    funds = cash + ore

    parts = [
        f"--- TURN BRIEFING (tick {tick}, ~{tick // 25}s game time) ---",
        f"Funds: ${funds} (cash=${cash} + ore=${ore}) | Power: {state.get('power_balance', 0):+d} | Harvesters: {eco.get('harvester_count', 0)} | Explored: {state.get('explored_percent', 0)}%",
    ]

    # Minimap (ASCII spatial overview)
    minimap = state.get("minimap", "")
    if minimap:
        parts.append(minimap)

    # Base center from buildings
    buildings = state.get("buildings_summary", [])
    if buildings:
        base_x = sum(b["cell_x"] for b in buildings) // len(buildings)
        base_y = sum(b["cell_y"] for b in buildings) // len(buildings)
        parts.append(f"Base center: ({base_x},{base_y})")

    # Compact unit summary grouped by type, with IDs, positions, and activity
    units = state.get("units_summary", [])
    if units:
        by_type = defaultdict(list)
        idle_ids = []
        for u in units:
            by_type[u["type"]].append(u)
            if u.get("idle") and u.get("can_attack"):
                idle_ids.append(u["id"])
        unit_parts = []
        for utype, us in by_type.items():
            entries = []
            for u in us:
                pos = f"{u['id']}@({u['cell_x']},{u['cell_y']})"
                if u.get("target_x") is not None:
                    pos += f"→({u['target_x']},{u['target_y']})"
                elif not u.get("idle"):
                    # Show short activity tag for non-idle units without tracked target
                    act = u.get("activity", "")
                    if act and act not in ("Idle", "Unknown", "Wait"):
                        tag = act[:3].lower()
                        pos += f"→{tag}"
                entries.append(pos)
            unit_parts.append(f"{len(us)}x{describe(utype)}[{','.join(entries)}]")
        line = f"Units: {' '.join(unit_parts)}"
        if idle_ids:
            line += f" | Idle: [{','.join(str(i) for i in idle_ids)}]"
        parts.append(line)
    else:
        parts.append(f"Units: {state.get('own_units', '?')}")

    # Compact building summary with IDs, positions, and production category
    _BLDG_CATEGORY = {"tent": "infantry", "barr": "infantry", "weap": "vehicle",
                       "hpad": "aircraft", "afld": "aircraft", "syrd": "ship", "spen": "ship",
                       "gun": "defense", "ftur": "defense", "tsla": "defense",
                       "sam": "defense", "agun": "defense", "pbox": "defense", "hbox": "defense"}
    if buildings:
        bldg_parts = []
        for b in buildings:
            cat = _BLDG_CATEGORY.get(b["type"], "")
            cat_str = f"[{cat}]" if cat else ""
            bldg_parts.append(f"{describe(b['type'])} #{b['id']} @({b['cell_x']},{b['cell_y']}){cat_str}")
        parts.append(f"Buildings: {' '.join(bldg_parts)}")
    else:
        parts.append(f"Buildings: {state.get('own_buildings', '?')} ({', '.join(describe(item) for item in state.get('building_types', []))})")

    # Enemy summary with IDs and positions (units + buildings)
    enemies = state.get("enemy_summary", [])
    enemy_bldgs = state.get("enemy_buildings_summary", [])
    if enemies or enemy_bldgs:
        enemy_parts = []
        if enemies:
            eby_type = defaultdict(list)
            for e in enemies:
                eby_type[e["type"]].append(e)
            for etype, es in eby_type.items():
                entries = ",".join(f"{e['id']}@({e['cell_x']},{e['cell_y']})" for e in es)
                enemy_parts.append(f"{len(es)}x{describe(etype)}[{entries}]")
        if enemy_bldgs:
            ebby_type = defaultdict(list)
            for b in enemy_bldgs:
                ebby_type[b["type"]].append(b)
            for btype, bs in ebby_type.items():
                entries = ",".join(f"{b['id']}@({b['cell_x']},{b['cell_y']})" for b in bs)
                enemy_parts.append(f"{len(bs)}x{describe(btype)}[{entries}]")
        # Average position of all visible enemies
        all_enemy_pos = (
            [(e["cell_x"], e["cell_y"]) for e in enemies]
            + [(b["cell_x"], b["cell_y"]) for b in enemy_bldgs]
        )
        avg_x = sum(p[0] for p in all_enemy_pos) // len(all_enemy_pos)
        avg_y = sum(p[1] for p in all_enemy_pos) // len(all_enemy_pos)
        parts.append(f"Enemies: {' '.join(enemy_parts)} center ({avg_x},{avg_y})")
    else:
        n_enemy = state.get("visible_enemy_units", 0)
        parts.append(f"Enemies: {'none visible' if n_enemy == 0 else f'{n_enemy} visible'}")

    prod = state.get("production_items", [])
    if prod:
        active = [p for p in prod if "@100%" not in p]
        ready = [p.split("@")[0] for p in prod if "@100%" in p]
        parts_prod = []
        if active:
            parts_prod.append(", ".join(for_llm(item) for item in active))
        if ready:
            parts_prod.append(f"READY TO PLACE: {', '.join(describe(item) for item in ready)}")
        parts.append(f"Production: {' | '.join(parts_prod)}")
    else:
        parts.append("Production: IDLE")

    available = state.get("available_production", [])
    if available:
        parts.append(f"Can build: {', '.join(describe(item) for item in available)}")

    alerts = state.get("alerts", [])
    if alerts:
        parts.append("ALERTS:")
        for a in alerts:
            parts.append(f"  ** {a}")

    parts.append("---")

    if state.get("done"):
        parts.append(f"GAME OVER: {state.get('result', '?')}")

    return "\n".join(parts)


def mcp_tools_to_openai(tools: list) -> list[dict]:
    """Convert MCP Tool schemas to OpenAI function calling format."""
    result = []
    for tool in tools:
        schema = tool.input_schema if hasattr(tool, 'input_schema') else {}
        # Clean up schema — remove 'title' which confuses some models
        params = dict(schema) if schema else {}
        params.pop("title", None)
        if "properties" not in params:
            params["properties"] = {}
            params["type"] = "object"

        result.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": params,
            },
        })
    return result


def _trace_message(trace: list[dict[str, Any]], *, phase: str, turn: int, message: dict[str, Any]) -> None:
    """Record a JSON-safe message trace entry independent of history compression."""
    entry: dict[str, Any] = {
        "phase": phase,
        "turn": turn,
        "role": message.get("role", ""),
    }
    if "content" in message and message.get("content") is not None:
        entry["content"] = message.get("content")
    if message.get("reasoning"):
        entry["reasoning"] = message.get("reasoning")
    if "tool_call_id" in message:
        entry["tool_call_id"] = message.get("tool_call_id")
    if "tool_calls" in message:
        entry["tool_calls"] = deepcopy(message.get("tool_calls", []))
    trace.append(entry)


def _append_traced_message(
    messages: list[dict[str, Any]],
    trace: list[dict[str, Any]],
    *,
    phase: str,
    turn: int,
    message: dict[str, Any],
) -> None:
    """Append a message to chat history and the persisted trace."""
    messages.append(message)
    _trace_message(trace, phase=phase, turn=turn, message=message)


def _sanitize_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive same-role messages for strict-alternation models (e.g. Mistral).

    Some models require strict user/assistant alternation and reject sequences
    like ``user → user`` or ``tool → user``.  This helper:
    1. Merges consecutive ``user`` messages by joining their content with newlines.
    2. Inserts a bridge ``assistant`` message when a ``tool`` result is followed
       by a ``user`` message (Mistral requires tool → assistant → user).
    """
    if not messages:
        return messages

    merged: list[dict] = [dict(messages[0])]
    for msg in messages[1:]:
        prev = merged[-1]
        # Merge consecutive user messages
        if msg["role"] == "user" and prev["role"] == "user":
            merged[-1] = {**prev, "content": prev["content"] + "\n\n" + msg["content"]}
            continue
        # Bridge: tool → user needs an assistant message in between
        if msg["role"] == "user" and prev["role"] == "tool":
            merged.append({"role": "assistant", "content": SANITIZE_BRIDGE})
        merged.append(msg)
    return merged


async def chat_completion(messages: list[dict], tools: list[dict], llm_config: LLMConfig) -> dict:
    """Call an OpenAI-compatible chat completions API.

    Works with OpenRouter, Ollama, LM Studio, or any endpoint
    implementing the OpenAI Chat Completions spec with tool calling.
    """
    clean_messages = _sanitize_messages(messages)
    payload = {
        "model": llm_config.model,
        "messages": clean_messages,
        "max_tokens": llm_config.max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if llm_config.temperature is not None:
        payload["temperature"] = llm_config.temperature
    if llm_config.top_p is not None:
        payload["top_p"] = llm_config.top_p
    if llm_config.reasoning_effort is not None:
        payload["reasoning"] = {"effort": llm_config.reasoning_effort}

    headers = dict(llm_config.extra_headers)
    if llm_config.api_key:
        headers["Authorization"] = f"Bearer {llm_config.api_key}"

    async with httpx.AsyncClient() as client:
        roles = [message.get("role", "?") for message in clean_messages]
        print(f"  [LLM] Sending {len(clean_messages)} messages to {llm_config.model}...")
        print(f"  [LLM] Roles: {' → '.join(roles)}")

        response = await client.post(
            llm_config.base_url,
            headers=headers,
            json=payload,
            timeout=llm_config.request_timeout_s,
        )

        if response.status_code != 200:
            error_text = response.text[:2000]
            raise RuntimeError(
                _format_llm_api_error(response.status_code, error_text, llm_config)
            )

        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as e:
            raise RuntimeError(f"LLM API error 502: invalid JSON response ({e})")

        if "error" in data:
            raise RuntimeError(f"LLM API error 500: {data['error']}")

        usage = data.get("usage", {})
        print(f"  [LLM] Response: {usage.get('prompt_tokens', '?')} prompt + {usage.get('completion_tokens', '?')} completion tokens")
        return data


def compress_history(messages: list[dict], keep_last: int = 40, trigger: int = 0) -> list[dict]:
    """Compress message history to stay within context limits.

    Keeps the system prompt and the last ``keep_last`` messages, replacing
    earlier messages with a state-aware summary that preserves critical
    game context (buildings, economy, strategy, military, errors).

    Args:
        keep_last: Number of recent messages to keep after compression.
        trigger: Compress when total messages exceed this threshold.
            0 (default) means ``keep_last * 2``.
    """
    threshold = trigger if trigger > 0 else keep_last * 2
    if len(messages) <= threshold:
        return messages

    system = messages[0]
    # Find a clean cut point: recent must not start with tool role
    cut = len(messages) - keep_last
    while cut < len(messages) and messages[cut].get("role") == "tool":
        cut += 1  # move cut forward to skip orphaned tool results
    if cut >= len(messages) - 2:
        return messages  # can't compress safely

    old_messages = messages[1:cut]
    recent = messages[cut:]

    # Extract game state context from old messages
    last_state = {}
    building_types = set()
    unit_types_produced = set()
    strategy_text = ""
    errors = []

    for msg in old_messages:
        # Extract planning strategy from early user messages
        if msg.get("role") == "user" and not strategy_text:
            content_str = msg.get("content", "")
            if isinstance(content_str, str):
                for line in content_str.split("\n"):
                    if line.strip().startswith("Strategy:"):
                        strategy_text = line.strip()
                        break

        if msg.get("role") != "tool":
            continue
        try:
            content = json.loads(msg["content"]) if isinstance(msg["content"], str) else msg["content"]
            if not isinstance(content, dict):
                continue

            # Track latest state snapshot
            if "tick" in content and "economy" in content:
                last_state = content

            # Track buildings built
            for bt in content.get("building_types", []):
                building_types.add(bt)

            # Track units produced (from build_unit notes)
            if "note" in content:
                note = content["note"]
                if isinstance(note, str) and "queued" in note:
                    # Extract unit/building name from "'name' ... queued"
                    m = re.search(r"'(\w+)'.*queued", note)
                    if m:
                        name = m.group(1)
                        # Distinguish units from buildings
                        if "per unit" in note or "each" in note:
                            unit_types_produced.add(name)
                        else:
                            building_types.add(name)

            # Track placement failures and errors
            if content.get("placement_failed"):
                errors.append("placement failed")
            elif "error" in content and isinstance(content["error"], str):
                err = content["error"]
                if len(err) < 80:
                    errors.append(err)
        except (json.JSONDecodeError, TypeError):
            pass

    # Build summary
    parts = [f"[History: {len(old_messages)} earlier messages removed]"]

    if last_state:
        eco = last_state.get("economy", {})
        parts.append(
            f"Last state at tick {last_state.get('tick', '?')}: "
            f"${eco.get('cash', '?')} cash, "
            f"{last_state.get('own_units', '?')} units, "
            f"{last_state.get('own_buildings', '?')} buildings"
        )

    if strategy_text:
        parts.append(strategy_text)

    if building_types:
        parts.append(f"Buildings built: {', '.join(sorted(building_types))}")

    if unit_types_produced:
        parts.append(f"Units produced: {', '.join(sorted(unit_types_produced))}")

    if last_state:
        mil = last_state.get("military", {})
        if mil:
            parts.append(
                f"Military: {mil.get('units_killed', 0)} kills, "
                f"{mil.get('units_lost', 0)} losses"
            )

    if errors:
        unique = list(dict.fromkeys(errors))[-3:]
        parts.append(f"Recent issues: {'; '.join(unique)}")

    parts.append(COMPRESSION_SUFFIX)

    return [
        system,
        {"role": "user", "content": "\n".join(parts)},
        *recent,
    ]


async def run_agent(server_url: str, llm_config: LLMConfig, trace: list):
    is_local = any(host in llm_config.base_url for host in ("localhost", "127.0.0.1"))
    if is_local and llm_config.request_timeout_s <= 120.0:
        llm_config = llm_config.model_copy(update={"request_timeout_s": 300.0})

    print(f"Connecting to {server_url}...")
    print(f"Model: {llm_config.model} @ {llm_config.base_url}")
    if is_local:
        print(f"Timeout: {int(llm_config.request_timeout_s)}s (local model)")

    if "openrouter.ai" in llm_config.base_url.lower():
        print("Checking model route for tool-calling support...")
        try:
            preflight_ok, preflight_err = await _preflight_tool_calling_support(llm_config)
        except Exception as error:
            print(f"  [ERROR] Preflight check failed: {error}")
            print("  Aborting before game launch (no match started).")
            return
        if not preflight_ok:
            print(f"  [ERROR] Preflight check failed: {preflight_err}")
            print("  Aborting before game launch (no match started).")
            return

    async with OpenRAMCPClient(base_url=server_url, message_timeout_s=300.0) as env:
        print("Resetting environment (launching OpenRA)...")
        await env.reset()

        mcp_tools = await env.list_tools()
        openai_tools = mcp_tools_to_openai(mcp_tools)
        tool_names = {tool["function"]["name"] for tool in openai_tools}
        print(f"Discovered {len(mcp_tools)} MCP tools")
        for tool in mcp_tools:
            print(f"  - {tool.name}: {tool.description[:60]}...")

        system_prompt = SYSTEM_PROMPT
        memory = GameMemory(MEMORY_DIR)
        event_tracker = EventTracker()
        memory_context = memory.get_context(max_entries=MEMORY_MAX_ENTRIES)
        if memory_context:
            system_prompt += f"\n\n## 历史对局经验\n{memory_context}"
            print(f"Loaded {memory.episode_count} episodes from memory (win rate: {memory.win_rate:.0%})")
        elif memory.episode_count > 0:
            print(f"Memory: {memory.episode_count} episodes loaded")
        else:
            print("Memory: empty (first game)")

        messages = [{"role": "system", "content": system_prompt}]
        _trace_message(trace, phase="setup", turn=0, message=messages[0])

        planning_strategy = ""
        planning_briefing = ""
        planning_status = await env.call_tool("get_planning_status")

        if planning_status.get("planning_enabled", True) is not False:
            print("Starting pre-game planning phase...")
            planning_data = await env.call_tool("start_planning_phase")
            planning_briefing = planning_data.get("briefing", "")

            if planning_data.get("planning_active"):
                max_planning_turns = planning_data.get("max_turns", 10)
                _append_traced_message(messages, trace, phase="planning", turn=0, message={"role": "user", "content": LOBBY_PLANNING_PROMPT.format(briefing=planning_briefing)})

                planning_done = False
                for planning_turn in range(max_planning_turns + 2):
                    try:
                        response = await chat_completion(messages, openai_tools, llm_config)
                    except (RuntimeError, httpx.ReadTimeout, httpx.ConnectTimeout) as error:
                        print(f"  [Planning] API error: {error}")
                        print("  Skipping planning phase.")
                        break

                    assistant_msg = response["choices"][0]["message"]
                    _append_traced_message(messages, trace, phase="planning", turn=planning_turn + 1, message=assistant_msg)
                    if assistant_msg.get("content"):
                        print(f"  [Planning] {assistant_msg['content'][:200]}")

                    tool_calls = assistant_msg.get("tool_calls", [])
                    if not tool_calls and assistant_msg.get("content") and planning_turn + 1 >= max_planning_turns:
                        result = await env.call_tool("end_planning_phase", strategy=assistant_msg["content"])
                        planning_strategy = result.get("strategy", "")
                        planning_done = True
                        _trace_message(trace, phase="planning", turn=planning_turn + 1, message={"role": "tool", "content": json.dumps(result)})
                        print(f"  [Planning] Turn budget used, reply taken as strategy: {planning_strategy[:150]}...")
                        break
                    if not tool_calls:
                        _append_traced_message(messages, trace, phase="planning", turn=planning_turn + 1, message={"role": "user", "content": PLANNING_NUDGE})
                        continue

                    for tool_call in tool_calls:
                        fn_name = tool_call["function"]["name"]
                        try:
                            fn_args = json.loads(tool_call["function"].get("arguments", "{}"))
                        except (json.JSONDecodeError, TypeError):
                            fn_args = {}

                        args_str = json.dumps(fn_args)
                        if len(args_str) > 80:
                            args_str = args_str[:80] + "..."
                        print(f"  [Planning Tool] {fn_name}({args_str})")

                        try:
                            result = await env.call_tool(fn_name, **args_from_llm(fn_args))
                        except Exception as error:
                            result = {"error": str(error)}

                        content = json.dumps(for_llm(result)) if not isinstance(result, str) else result
                        _append_traced_message(messages, trace, phase="planning", turn=planning_turn + 1, message={"role": "tool", "tool_call_id": tool_call["id"], "content": content})

                        if isinstance(result, dict):
                            if result.get("planning_complete"):
                                planning_strategy = result.get("strategy", "")
                                planning_done = True
                                print(f"  [Planning] Strategy: {planning_strategy[:150]}...")
                            elif result.get("planning_expired"):
                                planning_strategy = result.get("strategy", "")
                                planning_done = True
                                print(f"  [Planning] Expired: {result.get('reason', '?')}")

                    if planning_done:
                        break

                if not planning_done:
                    try:
                        result = await env.call_tool("end_planning_phase", strategy="(planning timed out, no explicit strategy)")
                        planning_strategy = result.get("strategy", "")
                        content = json.dumps(result) if not isinstance(result, str) else result
                        _append_traced_message(messages, trace, phase="planning", turn=max_planning_turns + 1, message={"role": "tool", "tool_call_id": "forced-end-planning", "content": content})
                    except Exception:
                        pass
                    print("  Planning phase timed out, proceeding to gameplay.")

                print(f"Planning phase complete. Strategy recorded: {bool(planning_strategy)}")
            else:
                print(f"  Planning: {planning_data.get('message', 'skipped')}")

        messages = [messages[0]]
        state = await env.call_tool("get_game_state")
        strategy_section = f"\n\n## Your Pre-Game Strategy\n{planning_strategy}\n" if planning_strategy else ""
        mcv_id = next((unit["id"] for unit in state.get("units_summary", []) if unit.get("type") == "mcv"), None)
        mcv_note = f" Your MCV is unit {mcv_id}." if mcv_id else ""
        gameplay_tools = [tool for tool in openai_tools if tool["function"]["name"] not in PLANNING_PHASE_TOOLS]
        print(f"Gameplay offers {len(gameplay_tools)} of {len(openai_tools)} tools; planning-phase tools removed")
        game_start = LOBBY_GAME_START.format(strategy_section=strategy_section, planning_briefing=planning_briefing, mcv_note=mcv_note)
        _append_traced_message(messages, trace, phase="gameplay", turn=0, message={"role": "user", "content": game_start})

        total_tool_calls = 0
        total_api_calls = 0
        start_time = time.time()
        game_done = False
        consecutive_errors = 0
        last_checkpoint_tick = 0
        checkpoint_just_fired = False

        turn = 0
        while True:
            elapsed = time.time() - start_time
            if elapsed >= MAX_TIME_S:
                print(f"\n  TIME LIMIT reached ({MAX_TIME_S}s). Stopping.")
                break
            turn += 1

            if llm_config.compression_strategy != "none":
                messages = compress_history(messages, keep_last=llm_config.keep_last_messages, trigger=llm_config.compression_trigger)

            if total_api_calls > 0:
                try:
                    briefing_state = await env.call_tool("get_game_state")
                    if isinstance(briefing_state, dict):
                        event_tracker.update_from_state(briefing_state)
                    briefing = format_state_briefing(briefing_state)
                    if briefing:
                        _append_traced_message(messages, trace, phase="gameplay", turn=turn, message={"role": "user", "content": briefing})
                        for alert in briefing_state.get("alerts", []):
                            print(f"  [ALERT] {alert}")
                    if isinstance(briefing_state, dict) and briefing_state.get("done"):
                        game_done = True
                        print(f"\n  GAME OVER: {briefing_state.get('result', '?').upper()} at tick {briefing_state.get('tick', '?')}")
                        break
                    current_tick = briefing_state.get("tick", 0) if isinstance(briefing_state, dict) else 0
                    if current_tick - last_checkpoint_tick >= CHECKPOINT_INTERVAL and current_tick > 0:
                        last_checkpoint_tick = current_tick
                        military = briefing_state.get("military", {})
                        economy = briefing_state.get("economy", {})
                        kill_ratio = military.get("kills_cost", 0) / max(military.get("deaths_cost", 1), 1)
                        timeline = event_tracker.format_timeline()
                        checkpoint = f"STRATEGY CHECKPOINT (t={current_tick}, ~{current_tick // 25}s)\nK/D value ratio: {kill_ratio:.2f} | Army: ${military.get('army_value', 0)} | Cash: ${economy.get('cash', 0)}\n"
                        if timeline:
                            checkpoint += f"{timeline}\n"
                        checkpoint += "Evaluate the current situation and adjust strategy. If the current approach is working, continue. If not, state clearly what needs to change."
                        _append_traced_message(messages, trace, phase="gameplay", turn=turn, message={"role": "user", "content": checkpoint})
                        checkpoint_just_fired = True
                        print(f"\n  {'=' * 50}")
                        print(f"  >>> CHECKPOINT FIRED at t={current_tick} (~{current_tick // 25}s)")
                        print(f"  >>> K/D={kill_ratio:.2f} | army=${military.get('army_value', 0)} | cash=${economy.get('cash', 0)}")
                        print(f"  {'=' * 50}")
                except Exception:
                    pass

            response = None
            for attempt in range(llm_config.max_retries):
                try:
                    response = await chat_completion(messages, gameplay_tools, llm_config)
                    break
                except (httpx.ReadTimeout, httpx.ConnectTimeout):
                    timeout_s = int(llm_config.request_timeout_s)
                    print(f"\n  [ERROR] Request timed out after {timeout_s}s.")
                    if is_local:
                        print("  [HINT] Local models can be slow. Increase the timeout in ~/.openra-rl/config.yaml:")
                        print(f"         llm.request_timeout_s: {timeout_s * 2}")
                    break
                except RuntimeError as error:
                    retriable = any(code in str(error) for code in ("429", "500", "502", "503", "504"))
                    if retriable and attempt < llm_config.max_retries - 1:
                        wait = llm_config.retry_backoff_s * (attempt + 1)
                        print(f"\n  [RETRY] Provider error, waiting {wait}s ({attempt + 1}/{llm_config.max_retries})...")
                        print(f"          {error}")
                        await asyncio.sleep(wait)
                    else:
                        print(f"\n  [ERROR] API call failed: {error}")
                        break
            if response is None:
                print("  [ERROR] Stopping agent.")
                break

            total_api_calls += 1
            assistant_msg = response["choices"][0]["message"]
            _append_traced_message(messages, trace, phase="gameplay", turn=turn, message=assistant_msg)

            if assistant_msg.get("content"):
                if checkpoint_just_fired:
                    print(f"\n  {'~' * 50}")
                    print("  <<< CHECKPOINT RESPONSE >>>")
                    print(f"  {assistant_msg['content'][:800]}")
                    print(f"  {'~' * 50}")
                    checkpoint_just_fired = False
                else:
                    print(f"\n  [LLM thinks] {assistant_msg['content'][:500]}")

            tool_calls = assistant_msg.get("tool_calls", [])
            if not tool_calls:
                content = assistant_msg.get("content", "(no content)")
                print(f"  [LLM] No tool calls. Response: {content[:100]}")
                _append_traced_message(messages, trace, phase="gameplay", turn=turn, message={"role": "user", "content": NO_TOOL_NUDGE})
                continue

            for tool_call in tool_calls:
                fn_name = tool_call["function"]["name"]
                try:
                    fn_args = json.loads(tool_call["function"].get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    fn_args = {}

                total_tool_calls += 1
                args_str = json.dumps(fn_args)
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                print(f"  [Tool] {fn_name}({args_str})")

                try:
                    result = await env.call_tool(fn_name, **args_from_llm(fn_args))
                    consecutive_errors = 0
                    if isinstance(result, dict):
                        event_tracker.update_from_tool_result(fn_name, fn_args, result, result.get("tick", 0))
                except Exception as error:
                    result = {"error": str(error)}
                    if fn_name not in tool_names:
                        close = difflib.get_close_matches(fn_name, tool_names, n=3, cutoff=0.4)
                        if any(keyword in fn_name.lower() for keyword in BUILD_KEYWORDS):
                            close += [build_tool for build_tool in BUILD_TOOLS if build_tool in tool_names and build_tool not in close]
                        if close:
                            result["suggested_tools"] = close

                if isinstance(result, dict) and "connection lost" in str(result.get("error", "")).lower():
                    consecutive_errors += 1
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        print(f"\n  GAME CRASHED: {consecutive_errors} consecutive connection errors. Stopping.")
                        game_done = True

                content = json.dumps(for_llm(result)) if not isinstance(result, str) else result
                _append_traced_message(messages, trace, phase="gameplay", turn=turn, message={"role": "tool", "tool_call_id": tool_call["id"], "content": content})

                if isinstance(result, dict) and result.get("done"):
                    game_done = True
                    print(f"\n  GAME OVER: {result.get('result', '?').upper()} at tick {result.get('tick', '?')}")

                if isinstance(result, dict):
                    result_preview = json.dumps(result)
                    if len(result_preview) > 500:
                        result_preview = result_preview[:500] + "..."
                    print(f"  [Result] {result_preview}")

            if total_api_calls % 5 == 0 or game_done:
                elapsed = time.time() - start_time
                print(f"  Turn {turn} | API calls: {total_api_calls} | Tool calls: {total_tool_calls} | Time: {elapsed:.0f}/{MAX_TIME_S}s")

            if game_done:
                break

        elapsed = time.time() - start_time
        print()
        print("=" * 70)
        print(f"Agent finished after {total_api_calls} API calls, {total_tool_calls} tool calls")
        print(f"Time: {elapsed:.1f}s ({elapsed / max(total_api_calls, 1):.1f}s per API call)")

        final = {}
        try:
            final = await env.call_tool("get_game_state")
            military = final.get("military", {})
            economy = final.get("economy", {})
            print(f"Result: {final.get('result', 'ongoing').upper()}")
            print()
            print("--- SCORECARD ---")
            print(f"  Planning:         {'ON — ' + planning_strategy[:100] if planning_strategy else 'OFF'}")
            print(f"  Ticks played:     {final.get('tick', '?')}")
            print(f"  Units killed:     {military.get('units_killed', 0)} (value: ${military.get('kills_cost', 0)})")
            print(f"  Units lost:       {military.get('units_lost', 0)} (value: ${military.get('deaths_cost', 0)})")
            print(f"  Buildings killed: {military.get('buildings_killed', 0)}")
            print(f"  Buildings lost:   {military.get('buildings_lost', 0)}")
            print(f"  Army value:       ${military.get('army_value', 0)}")
            print(f"  Assets value:     ${military.get('assets_value', 0)}")
            print(f"  Experience:       {military.get('experience', 0)}")
            print(f"  Orders issued:    {military.get('order_count', 0)}")
            print(f"  Cash remaining:   ${economy.get('cash', 0)}")
            print(f"  K/D cost ratio:   {military.get('kills_cost', 0) / max(military.get('deaths_cost', 1), 1):.2f}")
            print(f"  Own units:        {final.get('own_units', '?')}")
            print(f"  Own buildings:    {final.get('own_buildings', '?')}")
            print(f"  Explored:         {final.get('explored_percent', 0)}%")
            reward_vector = final.get("reward_vector", {})
            if reward_vector:
                print("  Reward vector:")
                for dimension, value in reward_vector.items():
                    print(f"    {dimension:15s} {value:+.3f}")
            print()
        except Exception as error:
            print(f"  (could not get final state: {error})")

        try:
            military = final.get("military", {})
            economy = final.get("economy", {})
            episode = {
                "result": final.get("result", "ongoing"),
                "ticks": final.get("tick", 0),
                "faction": final.get("faction", "unknown"),
                "opponent": briefing_opponents(planning_briefing),
                "stats": {
                    "units_killed": military.get("units_killed", 0),
                    "units_lost": military.get("units_lost", 0),
                    "kills_cost": military.get("kills_cost", 0),
                    "deaths_cost": military.get("deaths_cost", 0),
                    "buildings_killed": military.get("buildings_killed", 0),
                    "buildings_lost": military.get("buildings_lost", 0),
                    "army_value": military.get("army_value", 0),
                    "cash_remaining": economy.get("cash", 0),
                },
            }
            reflection_prompt = build_reflection_prompt(**episode, planning_strategy=planning_strategy, event_timeline=event_tracker.format_timeline())
            print("Generating post-game reflection...")
            reflection_response = await chat_completion([{"role": "system", "content": REFLECTION_SYSTEM_PROMPT}, {"role": "user", "content": reflection_prompt}], [], llm_config)
            if reflection_response:
                reflection, lessons = parse_reflection_response(reflection_response["choices"][0]["message"].get("content", ""))
                memory.add_episode(**episode, reflection=reflection, lessons=lessons, events=event_tracker.summary())
                memory.save()
                print(f"Memory saved: episode #{memory.episode_count} ({episode['result']})")
                if reflection:
                    print(f"  Reflection: {reflection[:150]}")
                for index, lesson in enumerate(lessons, 1):
                    print(f"  Lesson {index}: {lesson}")
            else:
                memory.add_episode(**episode, reflection="(reflection unavailable)", lessons=[], events=event_tracker.summary())
                memory.save()
                print(f"Memory saved: episode #{memory.episode_count} (no reflection)")
        except Exception as error:
            print(f"  [Memory] Reflection failed: {error}")

        print("=" * 70)
