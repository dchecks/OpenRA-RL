import logging
import os
import subprocess
import time

import httpx

from openra_env.bots.llm.agent import run_agent
from openra_env.bots.base import LobbyBot
from openra_env.bots.llm.telemetry import DebugTelemetry, TelemetryTrace
from openra_env.cli.wizard import load_saved_config
from openra_env.config import load_config

logger = logging.getLogger(__name__)

OLLAMA_KEEP_ALIVE = "1h"
LOBBY_PLANNING_PROMPT = """The match has not started yet. Every player is waiting on the loading screen until you reply, so answer in one reply.

{briefing}

Decide your strategy for this match from who you are, the map and the players above. Reply with a single call to end_planning_phase(strategy=...) giving your build order, economy plan,
army composition, and when and where you will attack. Do not call any other tool: the game starts as soon as you reply."""
LOBBY_GAME_START = "Game started!{strategy_section}\n\n## Your briefing\n{planning_briefing}{mcv_note}"
OLLAMA_START_WAIT_S = 30


class LLMBot(LobbyBot):
    lobby_type = "rl-agent"
    lobby_category = "LLM"

    @classmethod
    def saved_llm(cls) -> dict:
        return (load_saved_config() or {}).get("llm", {})

    @classmethod
    def lobby_name(cls) -> str:
        return f"LLM ({cls.saved_llm().get('model')})"

    @classmethod
    def ollama_running(cls, root: str) -> bool:
        try:
            return httpx.get(f"{root}/api/version", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    @classmethod
    def warm_up(cls):
        config = load_saved_config() or {}
        if config.get("provider") != "ollama":
            logger.info(f"LLMBot: Warm-up skipped reason=provider provider={config.get('provider')!r}")
            return

        llm = config.get("llm", {})
        root = llm["base_url"].split("/v1/")[0]
        if cls.ollama_running(root):
            logger.debug(f"LLMBot: Ollama already running at {root}")
        else:
            logger.info(f"LLMBot: Starting Ollama for {root}")
            subprocess.run(["open", "-g", "-j", "-a", "Ollama"], check=True)
            for _ in range(OLLAMA_START_WAIT_S):
                if cls.ollama_running(root):
                    break
                time.sleep(1)
            logger.info(f"LLMBot: Ollama started running={cls.ollama_running(root)}")

        logger.info(f"LLMBot: Loading model={llm['model']!r} keep_alive={OLLAMA_KEEP_ALIVE}")
        start = time.time()
        response = httpx.post(f"{root}/api/generate", json={"model": llm["model"], "keep_alive": OLLAMA_KEEP_ALIVE}, timeout=600)
        elapsed = time.time() - start
        if response.status_code != 200:
            logger.error(f"LLMBot: Model load failed model={llm['model']!r} status={response.status_code} body={response.text!r} {elapsed:.1f}s")
            return
        logger.info(f"LLMBot: Model loaded model={llm['model']!r} {elapsed:.1f}s")

    async def play(self, server_url: str, session_id: str):
        llm = self.saved_llm()
        logger.info(f"{session_id}: LLMBot starting agent model={llm.get('model')!r} base_url={llm.get('base_url')!r} server={server_url}")
        DebugTelemetry.ensure_hub(os.getppid())
        telemetry = DebugTelemetry(session_id, self.lobby_name())
        telemetry.status(f"Agent starting with model {llm.get('model')}; full log at {telemetry.log_path}")
        config = load_config(cli_overrides={
            "llm": llm,
            "agent": {"server_url": server_url, "bench_upload": False},
            "planning": {"max_turns": 1},
            "prompts": {"planning_prompt": LOBBY_PLANNING_PROMPT, "game_start": LOBBY_GAME_START},
        })
        await run_agent(config, verbose=True, trace=TelemetryTrace(telemetry))
        telemetry.status("Agent finished")
        logger.info(f"{session_id}: LLMBot agent finished")
