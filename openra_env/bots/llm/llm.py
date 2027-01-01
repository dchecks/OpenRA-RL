import logging
import os
import subprocess
import time
from pathlib import Path

import httpx
import yaml

from openra_env.bots.base import LobbyBot
from openra_env.bots.llm.agent import LLMConfig, run_agent
from openra_env.bots.llm.telemetry import DebugTelemetry, TelemetryTrace

logger = logging.getLogger(__name__)

SAVED_CONFIG_PATH = Path.home() / ".openra-rl" / "config.yaml"
OLLAMA_KEEP_ALIVE = "1h"
OLLAMA_START_WAIT_S = 30


class LLMBot(LobbyBot):
    lobby_type = "rl-agent"
    lobby_category = "LLM"

    @classmethod
    def saved_config(cls) -> dict:
        if not SAVED_CONFIG_PATH.exists():
            logger.debug(f"LLMBot: No saved config at {SAVED_CONFIG_PATH}")
            return {}
        return yaml.safe_load(SAVED_CONFIG_PATH.read_text(encoding="utf-8")) or {}

    @classmethod
    def saved_llm(cls) -> dict:
        return cls.saved_config().get("llm", {})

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
        config = cls.saved_config()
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
        await run_agent(server_url, LLMConfig(**llm), TelemetryTrace(telemetry))
        telemetry.status("Agent finished")
        logger.info(f"{session_id}: LLMBot agent finished")
