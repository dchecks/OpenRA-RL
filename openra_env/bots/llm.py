import logging

from openra_env.agent import run_agent
from openra_env.bots.base import LobbyBot
from openra_env.cli.wizard import load_saved_config
from openra_env.config import load_config

logger = logging.getLogger(__name__)


class LLMBot(LobbyBot):
    lobby_type = "rl-agent"
    lobby_category = "LLM"

    @classmethod
    def saved_llm(cls) -> dict:
        return (load_saved_config() or {}).get("llm", {})

    @classmethod
    def lobby_name(cls) -> str:
        return f"LLM ({cls.saved_llm().get('model')})"

    async def play(self, server_url: str):
        llm = self.saved_llm()
        logger.info(f"LLMBot: Starting agent model={llm.get('model')!r} base_url={llm.get('base_url')!r} server={server_url}")
        config = load_config(cli_overrides={"llm": llm, "agent": {"server_url": server_url, "bench_upload": False}})
        await run_agent(config, verbose=True)
        logger.info("LLMBot: Agent finished")
