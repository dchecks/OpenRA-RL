import importlib
import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

from openra_env.client import OpenRAEnv
from openra_env.local.debug_telemetry import DebugTelemetry
from openra_env.models import ActionType, OpenRAAction, OpenRAObservation

logger = logging.getLogger(__name__)

DEBUG_STATE_STEPS = 25
RELOAD_CHECK_SECONDS = 0.5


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


class BotReloader:
    def __init__(self, bot: LobbyBot):
        self.entry = type(bot).__module__
        self.package = self.entry.rsplit(".", 1)[0]
        self.folder = Path(sys.modules[self.entry].__file__).parent
        self.stamps = self.scan()
        self.checked = time.monotonic()

    def scan(self) -> dict[Path, float]:
        return {path: path.stat().st_mtime for path in self.folder.rglob("*.py")}

    def reload(self, bot: LobbyBot) -> bool:
        now = time.monotonic()
        if now - self.checked < RELOAD_CHECK_SECONDS:
            return False
        self.checked = now
        stamps = self.scan()
        if stamps == self.stamps:
            return False
        self.stamps = stamps
        class_name = type(bot).__name__
        modules = sorted(name for name in sys.modules if name.startswith(f"{self.package}.") and name != self.entry) + [self.entry]
        logger.info(f"{class_name}: Code changed in {self.folder}, reloading modules={modules}")
        try:
            self.reload_modules(modules)
        except Exception:
            logger.exception(f"{class_name}: Reload failed, still playing the previous code")
            return False
        rebound = self.rebind(bot)
        logger.info(f"{class_name}: Reloaded, playing the new code objects_rebound={rebound}")
        return True

    def reload_modules(self, modules: list[str]):
        pending = modules
        while pending:
            failed = []
            for module_name in pending:
                try:
                    importlib.reload(sys.modules[module_name])
                except ImportError:
                    failed.append(module_name)
            if len(failed) == len(pending):
                importlib.reload(sys.modules[failed[0]])
            pending = failed

    def rebind(self, root: object) -> int:
        seen: set[int] = set()
        stack = [root]
        rebound = 0
        while stack:
            value = stack.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, dict):
                stack.extend(value.keys())
                stack.extend(value.values())
            elif isinstance(value, (list, tuple, set, frozenset, deque)):
                stack.extend(value)
            elif type(value).__module__.startswith(f"{self.package}."):
                current = vars(sys.modules[type(value).__module__]).get(type(value).__name__)
                if isinstance(current, type) and current is not type(value):
                    value.__class__ = current
                    rebound += 1
                stack.extend(vars(value).values())
        return rebound


class ObservationBot(LobbyBot):
    lobby_category = "Custom"

    @abstractmethod
    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        ...

    async def prepare(self, obs: OpenRAObservation):
        logger.debug(f"{type(self).__name__}: Nothing to prepare")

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
            logger.info(f"{name}: Preparing while the game is held map={obs.map_info.map_name!r} tick={obs.tick}")
            started = time.monotonic()
            try:
                await self.prepare(obs)
            except Exception as error:
                logger.exception(f"{name}: prepare() failed, leaving the game")
                telemetry.status(f"prepare() failed: {error!r}")
                raise
            logger.info(f"{name}: Prepared elapsed={time.monotonic() - started:.1f}s")
            logger.info(f"{name}: Game started map={obs.map_info.map_name!r} tick={obs.tick}")
            telemetry.status(f"{type(self).__name__} playing map={obs.map_info.map_name!r}; full log at {telemetry.log_path}")
            steps = 0
            commands = []
            reloader = BotReloader(self)
            failure = ""
            while not result.done:
                if reloader.reload(self):
                    failure = ""
                try:
                    action = self.decide(result.observation)
                except Exception as error:
                    if repr(error) != failure:
                        failure = repr(error)
                        logger.exception(f"{name}: decide() failed, playing no-ops until the code changes")
                        telemetry.status(f"decide() failed: {failure}; playing no-ops until the code changes")
                    action = OpenRAAction(commands=[])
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
