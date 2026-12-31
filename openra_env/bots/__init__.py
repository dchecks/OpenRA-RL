from openra_env.bots.llm import LLMBot
from openra_env.bots.scripted import ScriptedBot

LOBBY_BOTS = {
    "rl-agent": LLMBot,
    "scripted-agent": ScriptedBot,
}
