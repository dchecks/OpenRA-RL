import json
import logging
from abc import ABC, abstractmethod

from openra_env.client import OpenRAEnv
from openra_env.local.debug_telemetry import DebugTelemetry
from openra_env.models import ActionType, OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)

DEBUG_STATE_STEPS = 25


class LobbyBot(ABC):
    lobby_type = ""
    lobby_category = ""
    game_pid = 0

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

    @classmethod
    def debug_state(cls, obs: OpenRAObservation, commands: list[dict]) -> dict:
        return {
            "tick": obs.tick,
            "economy": obs.economy.model_dump(exclude={"metadata"}),
            "own_units": len(obs.units),
            "own_buildings": len(obs.buildings),
            "visible_enemies": len(obs.visible_enemies) + len(obs.visible_enemy_buildings),
            "production": [queue.item for queue in obs.production],
            "commands": commands,
        }

    async def play(self, server_url: str, session_id: str):
        name = f"{session_id}: {type(self).__name__}"
        DebugTelemetry.ensure_hub(self.game_pid)
        telemetry = DebugTelemetry(session_id, self.lobby_name())
        logger.info(f"{name}: Connecting to {server_url}")
        async with OpenRAEnv(base_url=server_url, message_timeout_s=300.0) as env:
            result = await env.reset()
            obs = result.observation
            logger.info(f"{name}: Game started map={obs.map_info.map_name!r} tick={obs.tick}")
            telemetry.status(f"{type(self).__name__} playing map={obs.map_info.map_name!r}; full log at {telemetry.log_path}")
            steps = 0
            commands = []
            while not result.done:
                action = self.decide(result.observation)
                commands += [command.model_dump(mode="json", exclude_defaults=True) for command in action.commands if command.action != ActionType.NO_OP]
                result = await env.step(action)
                steps += 1
                obs = result.observation
                if steps % DEBUG_STATE_STEPS == 0:
                    telemetry.publish({"role": "tool", "phase": "gameplay", "turn": steps, "content": json.dumps(self.debug_state(obs, commands))})
                    commands = []
                if steps % 500 == 0:
                    logger.info(f"{name}: Playing step={steps} tick={obs.tick} cash={obs.economy.cash} units={len(obs.units)} buildings={len(obs.buildings)}")
            obs = result.observation
            logger.info(f"{name}: Game over result={obs.result!r} steps={steps} tick={obs.tick}")
            telemetry.status(f"Game over result={obs.result!r} steps={steps} tick={obs.tick}")
