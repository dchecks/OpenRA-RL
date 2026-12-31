import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from openra_env.local.debug_hub import HUB_URL

logger = logging.getLogger(__name__)


class DebugTelemetry:

    def __init__(self, session_id: str, bot_name: str):
        self.session_id = session_id
        self.bot_name = bot_name

    @classmethod
    def hub_running(cls) -> bool:
        try:
            return httpx.get(f"{HUB_URL}/health", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    @classmethod
    def ensure_hub(cls, game_pid: int):
        if cls.hub_running():
            logger.debug(f"Debug window already running at {HUB_URL}, following game_pid={game_pid}")
            httpx.post(f"{HUB_URL}/watch", json={"game_pid": game_pid}, timeout=1)
            return
        executable = Path(sys.executable).parent / "openra-rl"
        logger.info(f"Starting debug window {executable} game_pid={game_pid}")
        subprocess.Popen([str(executable), "debug-window", "--game-pid", str(game_pid)], stdin=subprocess.DEVNULL, start_new_session=True)

    def publish(self, entry: dict):
        event = {"session": self.session_id, "bot": self.bot_name, "time": datetime.now(timezone.utc).isoformat(), "entry": entry}
        try:
            httpx.post(f"{HUB_URL}/events", json=event, timeout=1)
        except httpx.HTTPError as error:
            logger.debug(f"{self.session_id}: Debug event not delivered reason={error!r}")

    def status(self, text: str):
        self.publish({"role": "status", "phase": "status", "content": text})


class TelemetryTrace(list):

    def __init__(self, telemetry: DebugTelemetry):
        super().__init__()
        self.telemetry = telemetry

    def append(self, entry: dict):
        super().append(entry)
        self.telemetry.publish(entry)
