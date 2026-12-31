import logging
from abc import ABC, abstractmethod

from openra_env.client import OpenRAEnv
from openra_env.models import OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)


class LobbyBot(ABC):
    lobby_type = ""
    lobby_category = ""

    @classmethod
    @abstractmethod
    def lobby_name(cls) -> str:
        ...

    @classmethod
    def warm_up(cls):
        logger.info(f"{cls.__name__}: Nothing to warm up")

    @abstractmethod
    async def play(self, server_url: str, session_id: str):
        ...


class ObservationBot(LobbyBot):
    lobby_category = "Custom"

    @abstractmethod
    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        ...

    async def play(self, server_url: str, session_id: str):
        name = f"{session_id}: {type(self).__name__}"
        logger.info(f"{name}: Connecting to {server_url}")
        async with OpenRAEnv(base_url=server_url, message_timeout_s=300.0) as env:
            result = await env.reset()
            obs = result.observation
            logger.info(f"{name}: Game started map={obs.map_info.map_name!r} tick={obs.tick}")
            steps = 0
            while not result.done:
                result = await env.step(self.decide(result.observation))
                steps += 1
                if steps % 500 == 0:
                    obs = result.observation
                    logger.info(f"{name}: Playing step={steps} tick={obs.tick} cash={obs.economy.cash} units={len(obs.units)} buildings={len(obs.buildings)}")
            obs = result.observation
            logger.info(f"{name}: Game over result={obs.result!r} steps={steps} tick={obs.tick}")
